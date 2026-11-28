import React from 'react';

export function StatusBadge({ tone = 'info', label }) {
  return (
    <span className={`status-badge tone-${tone}`}>
      <i />
      {label}
    </span>
  );
}
