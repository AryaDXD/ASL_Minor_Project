export type BufferShortcutAction =
  | 'INSERT_SPACE'
  | 'BACKSPACE'
  | 'REQUEST_CLEAR'
  | 'CANCEL_CLEAR'
  | 'TOGGLE_PAUSE'
  | 'EXIT_EDIT';

export type BufferAction = BufferShortcutAction;

export interface ShortcutKeyEventLike {
  key: string;
  code?: string;
  ctrlKey?: boolean;
  metaKey?: boolean;
  altKey?: boolean;
  activeTagName?: string | null;
  isContentEditable?: boolean;
}

export interface BufferShortcutContext {
  isEditingBuffer: boolean;
  isClearConfirmOpen: boolean;
  hasText: boolean;
}

const FOCUS_GUARDED_TAGS = new Set(['INPUT', 'TEXTAREA', 'SELECT', 'BUTTON']);

/**
 * Appends a single ASCII space character to the fingerspelling buffer.
 */
export function insertSpace(text: string): string {
  return `${text} `;
}

/**
 * Deletes the trailing UTF-16 character from the buffer; idempotent no-op on empty string.
 */
export function backspaceChar(text: string): string {
  return text.length === 0 ? '' : text.slice(0, -1);
}

/**
 * Resolves global keyboard shortcuts for the fingerspelling buffer while enforcing
 * strict activeElement focus guards (T-03-03) and edit-mode passthrough.
 */
export function resolveBufferShortcut(
  eventLike: ShortcutKeyEventLike,
  context: BufferShortcutContext
): BufferShortcutAction | null {
  if (context.isEditingBuffer) {
    return eventLike.key === 'Escape' ? 'EXIT_EDIT' : null;
  }

  const activeTag = eventLike.activeTagName ? eventLike.activeTagName.toUpperCase() : '';
  if (FOCUS_GUARDED_TAGS.has(activeTag) || Boolean(eventLike.isContentEditable)) {
    return null;
  }

  if (eventLike.ctrlKey || eventLike.metaKey || eventLike.altKey) {
    return null;
  }

  if (eventLike.code === 'Space' || eventLike.key === ' ') {
    return 'INSERT_SPACE';
  }

  if (eventLike.key === 'Backspace') {
    return 'BACKSPACE';
  }

  if (eventLike.key === 'Escape') {
    if (context.isClearConfirmOpen) {
      return 'CANCEL_CLEAR';
    }
    return context.hasText ? 'REQUEST_CLEAR' : null;
  }

  if (eventLike.code === 'KeyP' || eventLike.key.toLowerCase() === 'p') {
    return 'TOGGLE_PAUSE';
  }

  return null;
}
