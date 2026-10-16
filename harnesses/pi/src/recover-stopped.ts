/** Run only after the Python client has terminated all worker writers. */
import { prepareStoppedTurn } from "./session.js";
const [root, profile, attempt] = process.argv.slice(2);
if (!root || !profile || !attempt) throw new Error("Usage: recover-stopped ARTIFACT_ROOT PROFILE ATTEMPT");
process.stdout.write(await prepareStoppedTurn(root, profile, attempt) + "\n");
