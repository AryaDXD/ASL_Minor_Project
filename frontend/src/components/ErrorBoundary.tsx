import React from 'react';

export interface ErrorBoundaryProps {
  children: React.ReactNode;
}

interface ErrorBoundaryState {
  hasError: boolean;
}

export class ErrorBoundary extends React.Component<
  ErrorBoundaryProps,
  ErrorBoundaryState
> {
  constructor(props: ErrorBoundaryProps) {
    super(props);
    this.state = { hasError: false };
  }

  static getDerivedStateFromError(_error: Error): ErrorBoundaryState {
    return { hasError: true };
  }

  componentDidCatch(error: Error, errorInfo: React.ErrorInfo): void {
    console.error(
      'Workspace ErrorBoundary caught rendering error:',
      error.message,
      errorInfo.componentStack
    );
  }

  private handleReload = (): void => {
    if (typeof window !== 'undefined') {
      window.location.reload();
    }
  };

  render(): React.ReactNode {
    if (this.state.hasError) {
      return (
        <div className="min-h-screen bg-slate-950 text-slate-100 flex items-center justify-center p-6">
          <div
            className="max-w-md w-full bg-slate-900 border border-rose-600/80 rounded-xl p-6 space-y-4 shadow-xl"
            data-testid="error-boundary-fallback"
            role="alert"
          >
            <h1 className="text-xl font-semibold text-white">
              Workspace Error Encountered
            </h1>
            <p className="text-sm font-normal text-slate-300">
              A rendering error interrupted the ASL interpreter. Select Reload Application to restore the interface.
            </p>
            <button
              type="button"
              onClick={this.handleReload}
              className="bg-indigo-600 hover:bg-indigo-500 text-xs font-semibold text-white px-4 py-2 rounded focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
            >
              Reload Application
            </button>
          </div>
        </div>
      );
    }

    return this.props.children;
  }
}
