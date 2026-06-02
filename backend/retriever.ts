/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import { AppDocument, Chunk, Citation } from './types.js';
import { getEmbedding, cosineSimilarity } from './embeddings.js';
import { GoogleGenAI } from '@google/genai';

const ai = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
  httpOptions: {
    headers: {
      'User-Agent': 'aistudio-build',
    }
  }
});

// Primary global in-memory database
export const ALL_DOCUMENTS: Map<string, AppDocument> = new Map();
export const ALL_CHUNKS: Map<string, Chunk> = new Map();

export function addDocument(doc: AppDocument) {
  ALL_DOCUMENTS.set(doc.id, doc);
}

export function removeDocument(docId: string) {
  ALL_DOCUMENTS.delete(docId);
  // Delete all associated chunks
  for (const [id, chunk] of ALL_CHUNKS.entries()) {
    if (chunk.documentId === docId) {
      ALL_CHUNKS.delete(id);
    }
  }
}

export function addChunks(chunksList: Chunk[]) {
  chunksList.forEach(c => {
    ALL_CHUNKS.set(c.id, c);
  });
}

export function clearAll() {
  ALL_DOCUMENTS.clear();
  ALL_CHUNKS.clear();
}

/**
 * Calculates a lexical (bag of words) keyword similarity score.
 * Simple implementation of term overlap/match density
 */
function calculateLexicalScore(chunkText: string, queryWords: string[]): number {
  if (queryWords.length === 0) return 0;
  const chunkTextLower = chunkText.toLowerCase();
  
  let matches = 0;
  queryWords.forEach(word => {
    // Exact or partial word match
    if (chunkTextLower.includes(word)) {
      matches += 1;
      // Bonus if matched as a separate word boundary
      if (new RegExp(`\\b${word}\\b`).test(chunkTextLower)) {
        matches += 0.5;
      }
    }
  });

  return matches / queryWords.length;
}

/**
 * Multi-Query Expansion via Gemini - rephrases user search query into 3 angles
 */
export async function expandQuery(originalQuery: string): Promise<string[]> {
  const queries = [originalQuery];
  
  if (process.env.GEMINI_API_KEY && originalQuery.length > 5) {
    try {
      const response = await ai.models.generateContent({
        model: 'gemini-3.5-flash',
        contents: `Review the search query and provide 2 highly specific, distinct variations of it that use alternative synonyms or terminologies to search raw document contents.
        
QUERY: "${originalQuery}"

Return your output strictly as a JSON string array of 2 items, e.g. ["query variant 1", "query variant 2"]. Return NOTHING ELSE except the JSON array. Do not use Markdown tags.`,
      });

      const text = response.text?.trim() || '';
      const cleanJson = text.replace(/```json/g, '').replace(/```/g, '').trim();
      const variations = JSON.parse(cleanJson);
      
      if (Array.isArray(variations)) {
        variations.forEach(v => {
          if (typeof v === 'string' && v.length > 2 && !queries.includes(v)) {
            queries.push(v);
          }
        });
      }
    } catch (err) {
      console.error('[Query Expansion] Failsafe used. Skipping expansion:', err);
    }
  }

  return queries;
}

interface HybridSearchOptions {
  limit?: number;
  weights?: { semantic: number; lexical: number };
  documentFilter?: string[]; // list of specific document IDs
}

/**
 * Performs complete Hybrid Semantic-Lexical Search with Parent-Child Resolution.
 */
export async function hybridSearch(
  query: string,
  options: HybridSearchOptions = {}
): Promise<Chunk[]> {
  const limit = options.limit || 8;
  const weights = options.weights || { semantic: 0.7, lexical: 0.3 };
  const filterDocs = options.documentFilter || [];

  const queryEmbed = await getEmbedding(query);
  const queryLower = query.toLowerCase();
  // Filter out stop words for BM25-like matching
  const stopWords = new Set(['the', 'is', 'at', 'which', 'on', 'a', 'an', 'and', 'or', 'for', 'to', 'in', 'of', 'how', 'what', 'does']);
  const queryWords = queryLower
    .split(/[^a-zA-Z0-9]/)
    .filter(w => w.length > 2 && !stopWords.has(w));

  const scoredChunks: { chunk: Chunk; score: number }[] = [];

  // Scopes search to child chunks if matching, but will return parent chunks
  const searchPool = Array.from(ALL_CHUNKS.values());

  for (const chunk of searchPool) {
    // Apply visual/metadata filters if any
    if (filterDocs.length > 0 && !filterDocs.includes(chunk.documentId)) {
      continue;
    }

    let semanticScore = 0;
    if (chunk.embedding) {
      semanticScore = cosineSimilarity(queryEmbed, chunk.embedding);
    }

    const lexicalScore = calculateLexicalScore(chunk.text, queryWords);
    const hybridScore = (semanticScore * weights.semantic) + (lexicalScore * weights.lexical);

    // Filter noise/extremely low matches
    if (hybridScore > 0.05) {
      (scoredChunks as any).push({ chunk, score: hybridScore });
    }
  }

  // Sort by highest hybrid matches
  scoredChunks.sort((a: any, b: any) => b.score - a.score);

  // Return limited matched chunks (we preserve child ids, but resolve parent content!)
  const results: Chunk[] = [];
  const seenParentIds = new Set<string>();

  for (const item of scoredChunks as any) {
    if (results.length >= limit) break;

    const chunk = item.chunk;
    
    // Parent-Child Resolution Strategy:
    if (chunk.parentId) {
      // Resolve high-context parent!
      const parentChunk = ALL_CHUNKS.get(chunk.parentId);
      if (parentChunk) {
        if (!seenParentIds.has(parentChunk.id)) {
          seenParentIds.add(parentChunk.id);
          // Return the Parent details, but carrying the match relevance!
          results.push({
            ...parentChunk,
            id: chunk.id, // maintain child ID reference for citation snippets
            metadata: {
              ...parentChunk.metadata,
              childText: chunk.text, // snippet match
              matchScore: item.score,
            }
          });
        }
      } else {
        // Fallback to child itself if parent missing
        results.push({
          ...chunk,
          metadata: { ...chunk.metadata, matchScore: item.score }
        });
      }
    } else {
      // It is already a parent chunk
      if (!seenParentIds.has(chunk.id)) {
        seenParentIds.add(chunk.id);
        results.push({
          ...chunk,
          metadata: { ...chunk.metadata, matchScore: item.score }
        });
      }
    }
  }

  return results;
}

/**
 * Orchestrates Ensemble Multi-Query Retrieval
 * Expands queries, retrieves nodes, and aggregates scores
 */
export async function ensembleRetrieve(
  userQuery: string,
  options: HybridSearchOptions = {}
): Promise<{ chunks: Chunk[]; expandedQueries: string[] }> {
  // 1. Expand query
  const expandedQueries = await expandQuery(userQuery);
  console.log(`[Ensemble Retrieve] Searching for multiple expanded branches:`, expandedQueries);

  // 2. Fetch matches for each query branch
  const chunkMap: Map<string, { chunk: Chunk; maxScore: number }> = new Map();

  for (const q of expandedQueries) {
    const matched = await hybridSearch(q, { ...options, limit: 6 });
    matched.forEach(chunk => {
      const score = chunk.metadata.matchScore || 0.1;
      const existing = chunkMap.get(chunk.id);
      if (!existing || score > existing.maxScore) {
        chunkMap.set(chunk.id, { chunk, maxScore: score });
      }
    });
  }

  // 3. Compile aggregated nodes
  const aggregated = Array.from(chunkMap.values())
    .map(val => ({
      ...val.chunk,
      metadata: { ...val.chunk.metadata, matchScore: val.maxScore }
    }))
    .sort((a, b) => (b.metadata.matchScore || 0) - (a.metadata.matchScore || 0))
    .slice(0, options.limit || 8);

  return {
    chunks: aggregated,
    expandedQueries,
  };
}
