import { useEffect } from 'react';

export function useDocumentPolling(docs, reload, active = true, intervalMs = 2500) {
  const hasActiveJobs = Array.isArray(docs)
    ? docs.some((d) => d.status === 'queued' || d.status === 'running')
    : false;

  useEffect(() => {
    if (!active || !hasActiveJobs) return undefined;
    const timer = setInterval(() => {
      reload();
    }, intervalMs);
    return () => clearInterval(timer);
  }, [active, hasActiveJobs, reload, intervalMs]);

  return hasActiveJobs;
}
