import { Component, type ReactNode } from 'react';

interface Props { children: ReactNode; fallback?: ReactNode; }
interface State { error: Error | null; }

export default class ErrorBoundary extends Component<Props, State> {
  state: State = { error: null };

  static getDerivedStateFromError(error: Error): State {
    return { error };
  }

  render() {
    if (this.state.error) {
      return this.props.fallback ?? (
        <div className="flex-1 flex flex-col items-center justify-center gap-4 p-8 text-center">
          <div className="w-14 h-14 rounded-full bg-ball/10 border border-ball/20 flex items-center justify-center text-2xl">⚠️</div>
          <div>
            <p className="font-heading font-bold text-lg text-fg">Something went wrong</p>
            <p className="text-muted text-sm mt-1">{this.state.error.message}</p>
          </div>
          <button
            onClick={() => this.setState({ error: null })}
            className="btn-secondary text-xs"
          >
            Try again
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}
