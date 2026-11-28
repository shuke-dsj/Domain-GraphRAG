import React from 'react';
import { AlertTriangle, RefreshCw } from 'lucide-react';

export class ErrorBoundary extends React.Component {
  constructor(props) {
    super(props);
    this.state = { hasError: false, error: null };
  }

  static getDerivedStateFromError(error) {
    return { hasError: true, error };
  }

  handleReset = () => {
    this.setState({ hasError: false, error: null });
    this.props.onReset?.();
  };

  render() {
    if (this.state.hasError) {
      return (
        <div className="error-banner" role="alert" data-testid="error-boundary-fallback">
          <div className="error-banner-head">
            <span>
              <AlertTriangle size={16} /> 当前视图发生运行时异常
            </span>
            <button type="button" className="button secondary compact" onClick={this.handleReset}>
              <RefreshCw size={14} /> 重置当前视图
            </button>
          </div>
          <div>{this.state.error?.message || '组件渲染异常，可切换左侧导航或点击重置恢复。'}</div>
        </div>
      );
    }
    return this.props.children;
  }
}
