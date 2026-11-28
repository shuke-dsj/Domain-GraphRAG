import { useCallback, useEffect, useRef, useState } from 'react';

export function useAutoScroll(depValue) {
  const containerRef = useRef(null);
  const stickyRef = useRef(true);
  const [showScrollBottom, setShowScrollBottom] = useState(false);

  const handleScroll = useCallback(() => {
    const el = containerRef.current;
    if (!el) return;
    const distanceToBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    if (distanceToBottom <= 60) {
      stickyRef.current = true;
      setShowScrollBottom(false);
    } else if (distanceToBottom > 80) {
      stickyRef.current = false;
      setShowScrollBottom(true);
    }
  }, []);

  const scrollToBottom = useCallback(() => {
    const el = containerRef.current;
    if (!el) return;
    el.scrollTop = el.scrollHeight;
    stickyRef.current = true;
    setShowScrollBottom(false);
  }, []);

  useEffect(() => {
    const el = containerRef.current;
    if (!el || !stickyRef.current) return;
    el.scrollTop = el.scrollHeight;
  }, [depValue]);

  return { containerRef, handleScroll, showScrollBottom, scrollToBottom };
}
