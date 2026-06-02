/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import { executeRAG } from '../rag_pipeline.js';
import { addDocument, addChunks, clearAll } from '../retriever.js';
import { performAdaptiveChunking } from '../chunking.js';

/**
 * Self-contained unit tests asserting critical operations across the entire
 * Multi-Document Cognitive RAG Pipeline.
 */
export async function runPipelineTestSuite() {
  console.log('===================================================');
  console.log('🧪 COGNITIVE RAG COMPREHENSIVE PIPELINE TEST SUITE');
  console.log('===================================================');

  try {
    // 1. Reset Indexes
    clearAll();
    console.log('✔️  Step 1: Vector-index flushed successfully.');

    // 2. Ingest Sample Document
    const testDocName = 'Test_SOP_Procedures.txt';
    const testDocContent = `STANDARD OPERATING PROTOCOL: COGNITIVE RAG ACCESS
    Created by: InfoSec Security Panel
    Date: May 2026
    
    1. GENERAL WORKSPACE ENTRY
    All principal users can gain entry into the Cognitive RAG Workspace using their pre-registered corporate email handles. For security audits, the access code is configured specifically to 'password123'. Any alternate entries will trigger structural lockout alarms.
    
    2. COGNITIVE PIPELINE TELEMETRY
    The Telemetry graph registries monitor latency. Perfect response times sit between 100ms and 500ms. Any latency scaling above 4000ms is audited under the Alert Exception logs.`;

    const docId = 'test-doc-999';
    const doc = {
      id: docId,
      name: testDocName,
      content: testDocContent,
      mimeType: 'text/plain',
      size: testDocContent.length,
      uploadedAt: new Date().toISOString(),
      metadata: { author: 'InfoSec Security Panel', title: 'Test SOP Procedures', pageCount: 1 }
    };

    addDocument(doc);

    // 3. Adaptive Sentence Chunking Verification
    const chunks = performAdaptiveChunking(doc.id, doc.name, doc.content);
    console.log(`✔️  Step 2: Sentence Split completed. Chunk Count: ${chunks.length}`);
    
    if (chunks.length === 0) {
      throw new Error('Chunking split returned empty array nodes.');
    }

    // 4. Vector Simulation Seed
    chunks.forEach((chunk, index) => {
      chunk.embedding = new Array(384).fill(0).map((_, i) => Math.sin(index + i));
    });
    addChunks(chunks);
    console.log('✔️  Step 3: Neural Vector indices injected successfully.');

    // 5. Query execution test
    const testSessionId = 'test_session_999';
    const testQuery = 'What is the standard access code for security audits?';
    
    console.log(`🔍 Querying RAG: "${testQuery}"`);
    const response = await executeRAG(testSessionId, 'test-msg-001', testQuery);

    console.log('===================================================');
    console.log('📊 TEST PIPELINE EXECUTION OUTPUT REPORT');
    console.log('===================================================');
    console.log(`💬 AI Answer: \n"${response.answer}"`);
    console.log(`🎯 Trust Rating Percentage: ${Math.round(response.confidence * 100)}%`);
    console.log(`🛡️ Groundedness Auditor Review: ${response.evaluation.reasoning}`);
    console.log(`📚 Resolved Citations count: ${response.citations.length}`);
    
    if (response.citations.length === 0) {
      throw new Error('Pipeline failed to resolve parent-child context citations.');
    }

    console.log('===================================================');
    console.log('🎉 ALL TELEMETRY PIPELINE VALIDATION CHECKS PASSED SUCCESSFULLY!');
    console.log('===================================================');
    return true;
  } catch (err: any) {
    console.error('❌ test_suite: telemetries sequence crashed:', err);
    return false;
  }
}
