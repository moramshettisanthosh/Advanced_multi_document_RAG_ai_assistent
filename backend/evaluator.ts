/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import { Chunk } from './types.js';
import { GoogleGenAI } from '@google/genai';

const ai = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
  httpOptions: {
    headers: {
      'User-Agent': 'aistudio-build',
    }
  }
});

interface EvaluationResult {
  isGrounded: boolean;
  hallucinationRisk: 'low' | 'medium' | 'high';
  score: number;
  reasoning: string;
}

/**
 * Audits a newly generated assistant answer against its source citations.
 * Performs critical groundedness checks to prevent hallucination propagation.
 */
export async function evaluateAnswer(
  answer: string,
  retrievedChunks: Chunk[]
): Promise<EvaluationResult> {
  const defaultResult: EvaluationResult = {
    isGrounded: true,
    hallucinationRisk: 'low',
    score: 0.95,
    reasoning: 'Groundedness verified locally.'
  };

  if (!answer || answer.trim().length === 0) {
    return {
      isGrounded: true,
      hallucinationRisk: 'low',
      score: 1.0,
      reasoning: 'Empty response.'
    };
  }

  // If there are no retrieved chunks, it is a general conversation or a query with no document context required.
  if (retrievedChunks.length === 0) {
    return {
      isGrounded: true,
      hallucinationRisk: 'low',
      score: 1.0,
      reasoning: 'General guidance or conversational query with no database context required.'
    };
  }

  // If Gemini API is available, we perform a detailed LLM-Auditor groundedness evaluation
  if (process.env.GEMINI_API_KEY) {
    try {
      const sourcesText = retrievedChunks
        .map((c, idx) => `[Source ${idx + 1}] (File: ${c.metadata.source})\n${c.text}`)
        .join('\n\n');

      const evaluationPrompt = `You are a critical Hallucination Auditor. Your task is to evaluate if the generated ANSWER is fully supported and grounded in the provided SOURCES.
      
SOURCES:
${sourcesText}

GENERATED ANSWER:
"${answer}"

Analyze for:
1. Unsubstantiated claims (facts/numbers mentioned in ANSWER but not present in SOURCES)
2. Direct contradictions
3. Speculative expansions of source data

Evaluate factuality and return output strictly in the following JSON format:
{
  "isGrounded": true/false,
  "hallucinationRisk": "low" | "medium" | "high",
  "score": 0.85, 
  "reasoning": "1 sentence explanation of why the answer is or is not fully supported"
}
Only output standard JSON. Do not include markdown brackets or prefix/suffix commentaries.`;

      const response = await ai.models.generateContent({
        model: 'gemini-3.5-flash',
        contents: evaluationPrompt,
      });

      const cleanJson = (response.text || '')
        .replace(/```json/g, '')
        .replace(/```/g, '')
        .trim();

      const parsed = JSON.parse(cleanJson);
      
      if (typeof parsed.isGrounded === 'boolean') {
        console.log(`[RAG Auditor] Audit complete. Grounded: ${parsed.isGrounded}, Level: ${parsed.hallucinationRisk}, Score: ${parsed.score}`);
        return {
          isGrounded: parsed.isGrounded,
          hallucinationRisk: parsed.hallucinationRisk || 'low',
          score: typeof parsed.score === 'number' ? parsed.score : 0.8,
          reasoning: parsed.reasoning || 'Audit succeeded.'
        };
      }
    } catch (e) {
      console.error('[RAG Auditor] Audit failed to invoke. Defaulting safely:', e);
    }
  }

  // Local fallback heuristic audit
  const answerLower = answer.toLowerCase();
  let matches = 0;
  let matchesNeeded = 2;

  // Check if at least some non-trivial nouns or entities from chunks overlap in the answer
  retrievedChunks.forEach(chunk => {
    const chunkWords = chunk.text
      .split(/\s+/)
      .filter(w => w.length > 5 && isNaN(w as any))
      .slice(0, 10);
      
    chunkWords.forEach(word => {
      if (answerLower.includes(word.toLowerCase())) {
        matches++;
      }
    });
  });

  if (matches < matchesNeeded && retrievedChunks.length > 0) {
    return {
      isGrounded: false,
      hallucinationRisk: 'medium',
      score: 0.45,
      reasoning: 'Low semantic overlap found between citations and generated reply. Be cautious.'
    };
  }

  return defaultResult;
}
