/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

export interface AppDocument {
  id: string;
  name: string;
  content: string;
  mimeType: string;
  size: number;
  uploadedAt: string;
  metadata: {
    author?: string;
    title?: string;
    pageCount?: number;
    description?: string;
    [key: string]: any;
  };
}

export interface Chunk {
  id: string;
  documentId: string;
  parentId: string | null; // Null if it is a parent itself, or references parent chunk ID
  text: string;
  index: number;
  embedding?: number[];
  metadata: {
    source: string;
    page?: number;
    parentText?: string;
    [key: string]: any;
  };
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant' | 'system';
  content: string;
  timestamp: string;
  citations?: Citation[];
  confidence?: number; // 0 to 1
  evaluation?: {
    isGrounded: boolean;
    hallucinationRisk: 'low' | 'medium' | 'high';
    score: number;
    reasoning: string;
  };
  audioUrl?: string; // TTS output URL if requested
}

export interface Citation {
  id: string;
  documentId: string;
  documentName: string;
  snippet: string;
  score: number;
  page?: number;
}

export interface ChatSession {
  id: string;
  title: string;
  messages: ChatMessage[];
  createdAt: string;
  updatedAt: string;
}

export interface QueryAnalytic {
  id: string;
  query: string;
  timestamp: string;
  latencyMs: number;
  docCount: number;
  confidence: number;
  detectedHallucination: boolean;
}

export interface DashboardStats {
  totalDocuments: number;
  totalChunks: number;
  totalQueries: number;
  avgConfidence: number;
  hallucinationRate: number; // percentage of flagged queries
  analyticsList: QueryAnalytic[];
  commonKeywords: { text: string; value: number }[];
}
