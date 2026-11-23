Persistent notes: optional final decision field
Include "note":"..." alongside command and the other required fields in your final decision JSON.
Omit note or use an empty string when there is no new information. No note tool is available.
A valid decision saves at most 128 Unicode characters, including whitespace. Excess text is discarded;
it does not invalidate the command. An invalid decision saves no note. The next decision has a fresh
128-character allowance. The save receipt is included in the next observation prompt and reports
accepted_characters, requested_characters, remaining_write_characters and truncated.
All saved notes are automatically supplied verbatim and chronologically during interaction and final QA.
Notes are model-authored memory, not verified simulator state. Records are append-only and include the
decision index. Describe observed outcomes of earlier actions; the command accompanying this note has
not executed yet, so distinguish its intended effect from an observed result. Do not copy long reasoning.

Example of a compact note field (add it to your actual action JSON and required fields):
"note":"Kitchen: red mug left of sink. Grasp failed; gripper empty. Next: approach 0.2 m and retry."
Prioritize QA-relevant facts, action outcomes, and the next step; omit repeated task instructions.
Before writing, compare with the saved notes already in context. Save new durable facts,
changed outcomes or corrections; do not rewrite an unchanged scene or copy the optional
world_observation log. Preserve object identity, location, uncertainty and QA-relevant
evidence even when an observation log is disabled. Record corrections explicitly; old
notes remain in the append-only memory. Fit the most important facts within 128 characters
instead of relying on truncation. Omit note when there is no new durable information.
Saving a note does not require a tool call or an additional model response.
