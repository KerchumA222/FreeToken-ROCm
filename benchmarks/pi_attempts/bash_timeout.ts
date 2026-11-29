/**
 * Pi extension: the bash tool with a default timeout, so one command that never exits (a watcher, a server, a blocked
 * worker) cannot use up the rest of an attempt. Pi's own bash tool has no default.
 *
 * - no `timeout`: ATT_BASH_TIMEOUT seconds (600 unless set)
 * - `timeout: 0`: no timeout (Pi's own tool rejects 0, so this takes no valid value away)
 * - any other `timeout`: passed through unchanged
 *
 * Only the timeout parameter's description changes in what the model sees. The session records the model's own tool
 * call, not the resolved timeout.
 */
import { createBashToolDefinition } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";

const DEFAULT_SECS = Number(process.env.ATT_BASH_TIMEOUT || 600);

export default function (pi: any) {
	const base = createBashToolDefinition(process.cwd());
	pi.registerTool({
		...base,
		parameters: Type.Object({
			command: Type.String({ description: "Shell command to execute" }),
			timeout: Type.Optional(
				Type.Number({ description: `Timeout in seconds (default ${DEFAULT_SECS}; 0 for no timeout)` }),
			),
		}),
		async execute(id: string, params: { command: string; timeout?: number }, signal: any, onUpdate: any, ctx: any) {
			const t = params.timeout;
			const timeout = t === undefined ? DEFAULT_SECS : t === 0 ? undefined : t;
			return base.execute(id, { command: params.command, timeout }, signal, onUpdate, ctx);
		},
	});
}
