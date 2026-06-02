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

/**
 * Re-ranks retrieved nodes using LLM Cross-Similarity or highly-focused N-Gram Proximity.
 * Ensures the absolute most relevant chunks are placed at the beginning of the context windows.
 */
export async function rerankChunks(
  query: string,
  chunks: Chunk[],
  targetCount = 4
): Promise<Chunk[]> {
  if (chunks.length <= 1) return chunks;

  // Mode A: High Precision LLM Reranking (Cross-Encoder style)
  if (process.env.GEMINI_API_KEY) {
    try {
      const chunkItems = chunks.map((c, idx) => ({
        index: idx,
        filename: c.metadata.source,
        text: c.text.substring(0, 350) + (c.text.length > 350 ? '...' : '')
      }));

      const prompt = `You are an expert information retriever. Given the user search query and a list of candidate document snippets, rank the candidate snippets based on their relevance to answering the query.

QUERY: "${query}"

CANDIDATE SNIPPETS:
${JSON.stringify(chunkItems, null, 2)}

Provide your output strictly in the following JSON format as a sorted array of objects containing the index and a relevance score between 0.0 and 1.0. Example:
[
  { "index": 2, "score": 0.95 },
  { "index": 0, "score": 0.81 }
]
Only return standard JSON. Do not include markdown tags, preamble explanation, or lists.`;

      const response = await ai.models.generateContent({
        model: 'gemini-3.5-flash',
        contents: prompt,
      });

      const cleanJson = (response.text || '')
        .replace(/```json/g, '')
        .replace(/```/g, '')
        .trim();

      const rankedList = JSON.parse(cleanJson);
      
      if (Array.isArray(rankedList)) {
        const reranked: Chunk[] = [];
        rankedList.forEach((item: { index: number; score: number }) => {
          if (item.index >= 0 && item.index < chunks.length) {
            const originalChunk = chunks[item.index];
            reranked.push({
              ...originalChunk,
              metadata: {
                ...originalChunk.metadata,
                matchScore: item.score, // update with high-fidelity score
                reranked: true,
              }
            });
          }
        });

        // Add any missing chunks at the end with their original score
        chunks.forEach((c, idx) => {
          if (!reranked.some(rc => rc.id === c.id)) {
            reranked.push(c);
          }
        });

        console.log(`[Reranker] Successfully reranked ${chunks.length} chunks down to top ${targetCount} via Gemini.`);
        return reranked.slice(0, targetCount);
      }
    } catch (err) {
      console.error('[Reranker] Failed to invoke LLM reranker, falling back to algebraic density:', err);
    }
  }

  // Mode B: Local Algebraic Proximity/Phrase Alignment Reranker
  const queryTokens = query.toLowerCase().split(/\s+/).filter(t => t.length > 2);
  const rerankedPool = chunks.map(chunk => {
    const textLower = chunk.text.toLowerCase();
    let scoreMultiplier = 1.0;

    // 1. Exact phrase sub-string matching boosts relevance immensely
    if (textLower.includes(query.toLowerCase())) {
      scoreMultiplier += 0.8;
    }

    // 2. Keyword co-occurrence proximity
    let coOccur = 0;
    queryTokens.forEach(token => {
      if (textLower.includes(token)) coOccur += 1;
    });

    const proximityMultiplier = coOccur / Math.max(queryTokens.length, 1);
    scoreMultiplier += proximityMultiplier * 0.5;

    // 3. Document type / source weighting (if meta exists)
    if (chunk.metadata?.type === 'parent') {
      scoreMultiplier += 0.1; // minor parent bias
    }

    const currentScore = chunk.metadata.matchScore || 0.5;
    return {
      chunk,
      finalScore: currentScore * scoreMultiplier,
    };
  });

  // Sort and cut
  rerankedPool.sort((a, b) => b.finalScore - a.finalScore);
  
  return rerankedPool.map(item => ({
    ...item.chunk,
    metadata: {
      ...item.chunk.metadata,
      matchScore: parseFloat(item.finalScore.toFixed(3)),
    }
  })).slice(0, targetCount);
}
