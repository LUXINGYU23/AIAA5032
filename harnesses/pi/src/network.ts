import type { NetworkPolicy } from "./protocol.js";
function normalizedHost(value: string): string {
	return value.trim().toLowerCase().replace(/^\*\./, "").replace(/\.$/, "");
}

function hostMatches(hostname: string, configured: string): boolean {
	const host = normalizedHost(hostname);
	const expected = normalizedHost(configured);
	return host === expected || host.endsWith(`.${expected}`);
}

export function assertAllowedUrl(value: string, policy: NetworkPolicy): void {
	let url: URL;
	try {
		url = new URL(value);
	} catch {
		throw new Error("Network requests require absolute HTTP(S) URLs");
	}
	if (url.protocol !== "http:" && url.protocol !== "https:") {
		throw new Error("Network requests require HTTP(S) URLs");
	}
	if (policy.deniedHosts.some((host) => hostMatches(url.hostname, host))) {
		throw new Error(`network policy denies host: ${url.hostname}`);
	}
	if (policy.allowedHosts.length > 0 && !policy.allowedHosts.some((host) => hostMatches(url.hostname, host))) {
		throw new Error(`network policy does not allow host: ${url.hostname}`);
	}
}
