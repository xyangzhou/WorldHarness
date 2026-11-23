Perception query budget

Use at most {max_rounds} perception-tool rounds per decision. One response containing
one or more depth, current RGB, or historical RGB calls counts as one round.
Batch independent pixel queries and compatible tool calls instead of serially sampling
nearby pixels. Follow the tool batching restrictions for historical RGB.
Collect independent points for the same sensor in one read_depth_pixels call. Request
independent missing camera views in the same response when permitted. Wait for a result
before a dependent query whose coordinates or purpose cannot yet be determined.

All current perception tools read the same immutable snapshot for this decision.
They do not refresh the world or execute an intended movement. Check attached images
and existing measurements before asking for the same view or region again. Query only
when a concrete missing measurement can change the next action. Once the evidence is
sufficient, return the required final action JSON immediately; saying that you will
move or writing a note does not execute an action.
Reuse exact measurements already returned for this snapshot; repeating a successful
query cannot reveal a change. Failed, invalid or occluded readings may require a new
query. For isolated point measurements prefer pixels; use a region when its geometry
is needed. Do not substitute sparse points when an edge, surface or clearance needs
the full region. After a new snapshot, reassess evidence rather than treating old
measurements as current. No separate query rationale or prose narration is required.

After the perception budget is exhausted, further perception calls are prohibited
and removed from the available tool definitions. Do not call a tool from an earlier
round after it is removed. A reminder reports the remaining rounds after each
perception response. Use the
available evidence to submit a valid next action, including a cautious observation-
improving movement when appropriate. Do not invent measurements or report success
without evidence. Include any persistent note in the final action JSON; the per-decision
128-character note allowance still applies. All saved notes are already in context.
