import { readFile } from "node:fs/promises";
import { Type } from "typebox";
function validate(payload, task) {
  const errors = [];
  if (!payload || typeof payload !== "object" || Array.isArray(payload)) return ["payload must be an object"];
  const expected = Object.keys(task.candidate).sort();
  if (JSON.stringify(Object.keys(payload).sort()) !== JSON.stringify(expected)) return [`expected fields: ${expected.join(", ")}`];
  if (task.editable_bases) {
    if (!Array.isArray(payload.mutations)) return ["mutations must be an array"];
    const seen = new Set();
    for (const edit of payload.mutations) {
      if (!edit || Object.keys(edit).sort().join(",") !== "base,position") { errors.push("each edit needs position and base"); continue; }
      const p = edit.position;
      if (!Number.isInteger(p) || !Object.hasOwn(task.editable_bases, p) || seen.has(p)) errors.push(`noneditable or repeated position: ${p}`);
      if (!["A","C","G","T"].includes(edit.base) || edit.base === task.editable_bases[p]) errors.push(`invalid or unchanged base at ${p}`);
      seen.add(p);
    }
  } else {
    for (const [key, bounds] of Object.entries(task.candidate)) {
      const value = payload[key];
      if (bounds.every(x => typeof x === "string")) {
        if (!bounds.includes(value)) errors.push(`${key} must be one of ${bounds.join(", ")}`);
      } else if (typeof value !== "number" || !Number.isFinite(value) || value < bounds[0] || value > bounds[1]) errors.push(`${key} outside [${bounds}]`);
      if (["tenure", "restart_after"].includes(key) && !Number.isInteger(value)) errors.push(`${key} must be an integer`);
    }
  }
  return errors;
}
export default function(pi) {
  pi.registerTool({name:"inspect_task",label:"Inspect task",description:"Read the frozen task schema and permitted research context",parameters:Type.Object({}),async execute(_id,_params,_signal,_update,ctx) {
    const data=JSON.parse(await readFile(ctx.cwd+"/task.json","utf8"));
    return {content:[{type:"text",text:JSON.stringify(data)}],details:data};
  }});
  pi.registerTool({name:"validate_candidate",label:"Validate candidate",description:"Check domain bounds or editable DNA mask without evaluating the candidate",parameters:Type.Object({payload:Type.Object({}, {additionalProperties:true})}),async execute(_id,params,_signal,_update,ctx) {
    const task=JSON.parse(await readFile(ctx.cwd+"/task.json","utf8"));
    const errors=validate(params.payload,task);
    const result={valid:errors.length===0,errors,note:"Preflight only. Host submission also canonicalizes and checks duplicates against measured history."};
    return {content:[{type:"text",text:JSON.stringify(result)}],details:result};
  }});
}
