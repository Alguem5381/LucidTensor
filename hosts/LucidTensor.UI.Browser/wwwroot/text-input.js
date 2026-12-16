export function enableVirtualKeyboardInput() {
    const pendingKeys = new WeakMap();
    const isAvaloniaInput = element => element instanceof HTMLInputElement
        && element.classList.contains('avalonia-input-element');

    document.addEventListener('keydown', event => {
        if (!isAvaloniaInput(event.target))
            return;

        const character = event.key.length === 1 && !event.ctrlKey && !event.metaKey
            && !event.isComposing;
        pendingKeys.set(event.target, character ? event.key : null);
    }, true);

    for (const type of ['keyup', 'focusout'])
        document.addEventListener(type, event => pendingKeys.delete(event.target), true);

    document.addEventListener('beforeinput', event => {
        if (!isAvaloniaInput(event.target) || event.isComposing
            || event.inputType !== 'insertText' || !event.data || !event.cancelable)
            return;

        if (pendingKeys.get(event.target) === event.data) {
            pendingKeys.delete(event.target);
            return;
        }

        // Avalonia 12.1.1 drops text committed without a character keydown or composition.
        // https://github.com/AvaloniaUI/Avalonia/issues/22654
        event.preventDefault();
        event.target.dispatchEvent(new CompositionEvent('compositionend', {
            data: event.data,
            bubbles: true
        }));
    }, true);
}
