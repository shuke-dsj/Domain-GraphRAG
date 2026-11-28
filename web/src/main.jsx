import React from 'react';
import { createRoot } from 'react-dom/client';
import 'katex/dist/katex.min.css';
import './styles/tokens.css';
import './styles/layout.css';
import './styles/markdown.css';
import './styles/components.css';
import { App } from './App';
import { ConfirmProvider } from './components/ConfirmDialog';
import { ToastProvider } from './components/Toast';

createRoot(document.getElementById('root')).render(
  <ToastProvider>
    <ConfirmProvider>
      <App />
    </ConfirmProvider>
  </ToastProvider>
);
