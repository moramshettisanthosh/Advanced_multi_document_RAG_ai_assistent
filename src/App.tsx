import React, { useEffect, useState } from 'react';

type HealthResponse = {
  status: string;
  geminiApiKeyActive: boolean;
  timestamp: string;
};

export default function App() {
  const [status, setStatus] = useState<HealthResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetch('/api/health')
      .then((res) => {
        if (!res.ok) {
          throw new Error(`HTTP ${res.status}`);
        }
        return res.json();
      })
      .then((data) => setStatus(data))
      .catch((err) => setError(err.message));
  }, []);

  return (
    <div style={{ padding: '24px', fontFamily: 'system-ui, sans-serif' }}>
      <h1>RAG AI Assistant</h1>
      <p>Server endpoint: <strong>http://localhost:3000</strong></p>
      {error ? (
        <div style={{ color: 'red' }}>Health check failed: {error}</div>
      ) : status ? (
        <div>
          <p>Status: {status.status}</p>
          <p>Gemini API Key active: {String(status.geminiApiKeyActive)}</p>
          <p>Timestamp: {status.timestamp}</p>
        </div>
      ) : (
        <p>Loading health status…</p>
      )}
    </div>
  );
}
