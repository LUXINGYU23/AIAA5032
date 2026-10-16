import { parseTree, type Node as JsonNode, type ParseError } from "jsonc-parser";

const MAX_FRAME_BYTES = 1024 * 1024;

export function parseStrictJson(text: string, maxBytes = MAX_FRAME_BYTES): unknown {
	if (Buffer.byteLength(text, "utf8") > maxBytes) throw new Error("JSON exceeds size limit");
	let value: unknown;
	try {
		value = JSON.parse(text);
	} catch {
		throw new Error("invalid JSON");
	}
	const errors: ParseError[] = [];
	const root = parseTree(text, errors, { allowTrailingComma: false, disallowComments: true });
	if (!root || errors.length) throw new Error("invalid JSON");
	const inspect = (node: JsonNode): void => {
		if (node.type === "number") {
			const number = node.value as number;
			if (!Number.isFinite(number) || (Number.isInteger(number) && !Number.isSafeInteger(number))) {
				throw new Error("JSON number is not finite or exceeds exact integer range");
			}
		}
		if (node.type === "object") {
			const names = new Set<string>();
			for (const property of node.children ?? []) {
				const key = property.children?.[0]?.value;
				if (typeof key !== "string" || names.has(key)) throw new Error("duplicate JSON object key");
				names.add(key);
			}
		}
		for (const child of node.children ?? []) inspect(child);
	};
	inspect(root);
	return value;
}
