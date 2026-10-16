/** Turn-scoped, digest-verified task data for trusted task tool extensions.
 * No oracle, filesystem path supplied by an agent, or research logic lives here.
 */
import { resolve } from "node:path";
const contexts = new Map<string, Record<string, unknown>>();

export function bindResearchContext(workspace: string, context?: Record<string, unknown>): void {
    const key = resolve(workspace);
    contexts.delete(key);
    if (context !== undefined) contexts.set(key, structuredClone(context));
}

export function readResearchContext(workspace: string): Record<string, unknown> {
    const value = contexts.get(resolve(workspace));
    if (!value) throw new Error("research context is unavailable for this turn");
    return structuredClone(value);
}
