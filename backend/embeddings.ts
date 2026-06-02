/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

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
 * Calculates cosine similarity between two dimensional vectors
 */
export function cosineSimilarity(vecA: number[], vecB: number[]): number {
  if (!vecA || !vecB || vecA.length !== vecB.length) return 0;
  
  let dotProduct = 0;
  let normA = 0;
  let normB = 0;
  
  for (let i = 0; i < vecA.length; i++) {
    dotProduct += vecA[i] * vecB[i];
    normA += vecA[i] * vecA[i];
    normB += vecB[i] * vecB[i];
  }
  
  if (normA === 0 || normB === 0) return 0;
  return dotProduct / (Math.sqrt(normA) * Math.sqrt(normB));
}

/**
 * Generates embeddings for a single text chunk.
 * Falls back to local character/trigram TF-IDF vectorizer if Gemini API key is missing.
 */
export async function getEmbedding(text: string): Promise<number[]> {
  if (process.env.GEMINI_API_KEY) {
    try {
      const response = await ai.models.embedContent({
        model: 'gemini-embedding-2-preview',
        contents: text,
      });
      const resp = response as any;
      if (resp.embedding?.values) {
        return resp.embedding.values;
      } else if (resp.embeddings?.values) {
        return resp.embeddings.values;
      } else if (Array.isArray(resp.values)) {
        return resp.values;
      }
    } catch (err) {
      console.error('Gemini Embedding API call failed. Using fallback vectorizer:', err);
    }
  }
  
  // Local fallback vector generation if key is not set or API fails
  return localTrigramVector(text);
}

/**
 * Generates embeddings for multiple texts in batches
 */
export async function getEmbeddingsBatch(texts: string[]): Promise<number[][]> {
  const embeddings: number[][] = [];
  
  // We process in batch or sequential to prevent rate limits
  for (const text of texts) {
    const emb = await getEmbedding(text);
    embeddings.push(emb);
  }
  
  return embeddings;
}

/**
 * Robust seedable hashing function to convert text to high-quality sparse features
 * for similarity matches when offline or missing the API key.
 */
function localTrigramVector(text: string, dimensions = 384): number[] {
  const vector = new Array(dimensions).fill(0);
  const clean = text.toLowerCase().replace(/[^a-z0-9\s]/g, '');
  const words = clean.split(/\s+/).filter(w => w.length > 2);
  
  // Trigrams
  for (const word of words) {
    for (let i = 0; i < word.length - 2; i++) {
      const trigram = word.substring(i, i + 3);
      const hash = simpleHash(trigram, dimensions);
      vector[hash] += 1;
    }
    // Also use complete words to guarantee exact keywords match highly
    const wordHash = simpleHash(word, dimensions);
    vector[wordHash] += 2;
  }
  
  // Normalize vector
  let sumSq = 0;
  for (let i = 0; i < dimensions; i++) {
    sumSq += vector[i] * vector[i];
  }
  
  const magnitude = Math.sqrt(sumSq);
  if (magnitude > 0) {
    for (let i = 0; i < dimensions; i++) {
      vector[i] /= magnitude;
    }
  }
  
  return vector;
}

function simpleHash(str: string, maxVal: number): number {
  let hash = 0;
  for (let i = 0; i < str.length; i++) {
    const char = str.charCodeAt(i);
    hash = (hash << 5) - hash + char;
    hash = hash & hash; // Convert to 32bit integer
  }
  return Math.abs(hash) % maxVal;
}
