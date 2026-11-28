import { useCallback, useRef, useState } from 'react';
import { endpoints } from '../api/endpoints';

export function useNodeDetails() {
  const [node, setNodeState] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const requestRef = useRef(0);

  const setNode = useCallback((value) => {
    requestRef.current += 1;
    setNodeState(value);
    setLoading(false);
    setError(null);
  }, []);

  const select = useCallback(async (target) => {
    const id = ++requestRef.current;
    setLoading(true);
    setError(null);
    setNodeState(null);
    try {
      const result = await endpoints.graphNode(target);
      if (id === requestRef.current) setNodeState(result);
    } catch (e) {
      if (id === requestRef.current) setError(e);
    } finally {
      if (id === requestRef.current) setLoading(false);
    }
  }, []);

  return { node, setNode, select, loading, error };
}
