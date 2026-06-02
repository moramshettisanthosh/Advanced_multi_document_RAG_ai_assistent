/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import { GoogleGenAI } from '@google/genai';
import { Chunk, ChatMessage, Citation, QueryAnalytic } from './types.js';
import { getOrCreateSession, updateSession, rewriteQuery } from './memory_manager.js';
import { ensembleRetrieve } from './retriever.js';
import { rerankChunks } from './reranker.js';
import { evaluateAnswer } from './evaluator.js';

const ai = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
  httpOptions: {
    headers: {
      'User-Agent': 'aistudio-build',
    }
  }
});

// In-Memory database for analytics logs
export const GLOBAL_ANALYTICS: QueryAnalytic[] = [];

interface RagPipelineResponse {
  answer: string;
  citations: Citation[];
  confidence: number;
  evaluation: {
    isGrounded: boolean;
    hallucinationRisk: 'low' | 'medium' | 'high';
    score: number;
    reasoning: string;
  };
  expandedQueries: string[];
}

/**
 * Executes a full RAG cycle synchronously (returning final object including evaluations)
 */
export async function executeRAG(
  sessionId: string,
  userMessageId: string,
  userQuery: string,
  documentFilter?: string[]
): Promise<RagPipelineResponse> {
  const startTime = Date.now();
  console.log(`[RAG Pipeline] Executing RAG for Session: ${sessionId} | Query: "${userQuery}"`);

  // 1. Memory Retrieval & Session state
  const session = getOrCreateSession(sessionId);
  const activeHistory = session.messages;

  // 2. Query Rewriting (Contextualization)
  const expandedQuery = await rewriteQuery(userQuery, activeHistory);

  // 3. Ensemble Hybrid Retrieval (Vector similarity + BM25 overlay)
  const { chunks, expandedQueries } = await ensembleRetrieve(expandedQuery, {
    limit: 8,
    documentFilter,
  });

  // 4. Cross-Encoder Reranking
  const rankedChunks = await rerankChunks(expandedQuery, chunks, 4);

  // 5. Context compilation and Prompt Building
  const contextText = rankedChunks.map((c, index) => {
    return `[Document ID: ${c.documentId}] Source File: "${c.metadata.source}" (Similarity: ${(c.metadata.matchScore || 0).toFixed(3)})\nText Segment:\n${c.text}`;
  }).join('\n\n---\n\n');

  let assistantReply = '';
  
  if (process.env.GEMINI_API_KEY) {
    try {
      if (rankedChunks.length === 0) {
        const systemInstruction = `You are a helpful and expert "Advanced RAG AI Assistant".
No relevant document source passages matching the user's query could be found in the system.

If the user's query is a friendly greeting, polite introduction, or general question about who you are or what this workspace is (e.g., "hello", "hi", "how are you", "who are you"):
Respond warmly, conversationally, and helpfully. Explain clearly that you are a RAG assistant ready to analyze their compiled documents, and politely guide them to upload their documents in the "Knowledge Corpus Repository" tab in the sidebar to start indexing files.

If the user query is a specific factual search or question (e.g. asking for specific metrics, numbers, or reports) that requires sources:
Politely inform them that no document sources inside the index matched their search. Remind them they should upload relevant files (PDFs, DOCX, TXT, CSV, JSON, images) using the Repository tab to seed the database and try their query again.`;

        const response = await ai.models.generateContent({
          model: 'gemini-3.5-flash',
          contents: [
            { text: systemInstruction },
            { text: `Query: ${userQuery}` }
          ]
        });
        assistantReply = response.text || '';
      } else {
        const systemInstruction = `You are an expert, highly meticulous "Advanced RAG AI Assistant". 
Your core directive is to answer the user's query strictly and solely based upon the retrieved factual documents provided in the CONTEXT segment below.

CONTEXT segment:
${contextText}

GUARDRAILS & RULES:
1. Answer the question comprehensively but do NOT make claims or introduce details that are not substantiated by the CONTEXT.
2. If the answer cannot be formulated from the context alone, state clearly: "I cannot find sufficient supporting details in the uploaded documents."
3. Include inline source citation bracket markers like [Source File] where they correspond to supporting facts. Make sure the citations reference the direct filenames.
4. Keep the writing style objective, neutral, and clear.`;

        const response = await ai.models.generateContent({
          model: 'gemini-3.5-flash',
          contents: [
            { text: systemInstruction },
            { text: `Query: ${userQuery}` }
          ]
        });
        assistantReply = response.text || '';
      }
    } catch (err: any) {
      console.error('RAG Generation failed:', err);
      assistantReply = `[Generation Error] Failed to generate AI response. Details: ${err.message}`;
    }
  } else {
    // Elegant mockup response when API key is missing to keep the sandbox fully functional
    if (rankedChunks.length === 0) {
      assistantReply = `**[SANDBOX NOTICE] Set your Gemini API Key in secrets (Settings > Secrets) to enable AI responses.**

No relevant source document passages could be found in the system. Please upload documents in the Repository tab or refine your keywords.`;
    } else {
      assistantReply = `**[SANDBOX NOTICE] Set your Gemini API Key in secrets (Settings > Secrets) to enable AI responses.**

Here are the retrieved and reranked passages found in your document vector store for query "${userQuery}":
` + rankedChunks.map((c, i) => `\n🔍 *From "${c.metadata.source}" (Relevance: ${(c.metadata.matchScore || 0).toFixed(2)})*\n> ${c.text.substring(0, 200)}...`).join('\n');
    }
  }

  // 6. Source citation compiler
  const citations: Citation[] = rankedChunks.map(c => ({
    id: c.id,
    documentId: c.documentId,
    documentName: c.metadata.source,
    snippet: c.metadata.childText || c.text.substring(0, 180) + '...',
    score: c.metadata.matchScore || 0.8,
  }));

  // 7. Groundedness Evaluation Audit (Hallucination reduction)
  const evaluationResult = await evaluateAnswer(assistantReply, rankedChunks);

  const confidenceScore = evaluationResult.score;

  // 8. Record Metric Analytics log
  const latencyMs = Date.now() - startTime;
  const analytic: QueryAnalytic = {
    id: Math.random().toString(36).substring(2, 9),
    query: userQuery,
    timestamp: new Date().toISOString(),
    latencyMs,
    docCount: rankedChunks.length,
    confidence: confidenceScore,
    detectedHallucination: !evaluationResult.isGrounded,
  };
  GLOBAL_ANALYTICS.push(analytic);

  // 9. Update live Chat History Memory
  const userMsg: ChatMessage = {
    id: userMessageId,
    role: 'user',
    content: userQuery,
    timestamp: new Date().toISOString(),
  };

  const assistantMsgId = Math.random().toString(36).substring(2, 11);
  const assistantMsg: ChatMessage = {
    id: assistantMsgId,
    role: 'assistant',
    content: assistantReply,
    timestamp: new Date().toISOString(),
    citations,
    confidence: confidenceScore,
    evaluation: evaluationResult,
  };

  session.messages.push(userMsg);
  session.messages.push(assistantMsg);
  updateSession(session);

  return {
    answer: assistantReply,
    citations,
    confidence: confidenceScore,
    evaluation: evaluationResult,
    expandedQueries,
  };
}

/**
 * Computes dashboard aggregation stats across all global system metrics
 */
export function getDashboardStats() {
  const totalDocs = Array.from(new Set(GLOBAL_ANALYTICS.map(a => a.docCount))).length; // approximation or count Map
  const totalQueries = GLOBAL_ANALYTICS.length;
  
  let avgConfidence = 0;
  let hallucinationCount = 0;
  
  if (totalQueries > 0) {
    const sumConf = GLOBAL_ANALYTICS.reduce((acc, curr) => acc + curr.confidence, 0);
    avgConfidence = sumConf / totalQueries;
    hallucinationCount = GLOBAL_ANALYTICS.filter(a => a.detectedHallucination).length;
  }

  // Common keywords tracker from analytics searches
  const keywordMap: Map<string, number> = new Map();
  GLOBAL_ANALYTICS.forEach(a => {
    const words = a.query.toLowerCase().split(/\s+/).filter(w => w.length > 4);
    words.forEach(w => {
      keywordMap.set(w, (keywordMap.get(w) || 0) + 1);
    });
  });

  const commonKeywords = Array.from(keywordMap.entries())
    .map(([text, value]) => ({ text, value }))
    .sort((a, b) => b.value - a.value)
    .slice(0, 10);

  return {
    totalQueries,
    avgConfidence: parseFloat(avgConfidence.toFixed(2)),
    hallucinationRate: totalQueries > 0 ? parseFloat(((hallucinationCount / totalQueries) * 100).toFixed(1)) : 0,
    analyticsList: GLOBAL_ANALYTICS.slice(-25).reverse(), // last 25 logs
    commonKeywords,
  };
}
