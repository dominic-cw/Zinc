// Which setup path "Try again" repeats: the one the user started, never the other one
// (a failed raw-checkpoint run must not turn into a package download, or back).
export type SetupPath = 'package' | 'raw';

export function retryPath(started: SetupPath | null, packageOffered: boolean): SetupPath {
	return started ?? (packageOffered ? 'package' : 'raw');
}
