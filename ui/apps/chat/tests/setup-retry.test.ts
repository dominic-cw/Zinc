// "Try again" in the setup wizard repeats the path the user clicked.
import { expect, test } from 'bun:test';
import { retryPath } from '../src/lib/components/app/zinc/setup-retry.ts';

test('a failed raw run retries the raw path even while the package is offered', () => {
	expect(retryPath('raw', true)).toBe('raw');
	expect(retryPath('package', true)).toBe('package');
});

test('after a reload (nothing started here) the offered package comes first', () => {
	expect(retryPath(null, true)).toBe('package');
	expect(retryPath(null, false)).toBe('raw');
});
