# From a visible history to one memory

## Input boundary

The core consumes one visible string, one public query, a memory wrapper and a local token counter. The caller controls the cutoff. A passage occupies a half-open interval of Unicode characters in the original visible string. Selection never needs a task name, reference path, answer, reader service or vector index.

Lines form the initial records. Lines longer than 525 characters are split near sentence boundaries, then spaces, then at 400 characters if needed. Original whitespace and offsets survive. The parser retains punctuation used for sentence boundaries, including the ideographic full stop. Query terms use case folding, an English stop list, inflection rules and explicit synonym classes. Lexical retrieval prioritizes weighted overlap, phrase and title matches, then earlier unit IDs on equal scores.

## Initial groups

Ordered clauses and directed facts can propose groups. Generic proposals include point hits, pairs, triples, distant lexical bridges, local context and evenly spaced neighborhoods. Each group keeps its source intervals and a claim that competing groups can share. The 20 fixed features include union coverage, the weakest hit, complementarity beyond the strongest hit, phrase and entity matches, and shared constraints.

The selector combines the proposal prior with the group score, lift over individual members, substitution margin and joint contribution. A safe upper bound skips some dominated non-link offers. Ranking and the link threshold use unrounded values. Trace rounding has no role in comparison. A heap revisits marginal gains as competing claims, locations and words become covered. Equal priorities use proposal order. The length correction is `(1 + characters / 1400) ** 0.17` and the marginal gain floor is 0.031.

For empty-wrapper cost `e` and cap `B`, the soft target is `e + int(0.74 * (B - e))`. The first offer may spend the hard cap. The same applies when the strongest adjusted link score exceeds 2.7. In that branch, offers below the best score minus 2.3 are dominated. The selector can stop after 14 capacity skips once something has been selected. It checks the final union with the actual meter, removes the last accepted group if needed, then removes groups that add no coordinates.

## Two completion checks

**Relationship recovery.** Numbered statements are parsed into subject, object, normalized left phrase, relation cues and ordinal. A strictly greater ordinal supersedes the previous active record with the same left phrase. Equal ordinals retain the original tie behavior. Subject matches favor longer names. A unique boundary match can remove one copula and one determiner. Ordinary paths may reach five edges. During proposal, the selector can reserve an unsupported continuation with one outgoing choice and unresolved cues.

Recovery requires a selected one-edge prefix, no selected longer path from that edge, a successor outside the current coverage, at least two remaining cues including an uncommon one, and a leading relevant query term that has not already been consumed. All eligible paths must agree on one successor. A successful affordable addition ends the procedure.

**Event spacing.** Up to ten query lines with at least three terms contribute to alignment. Completion requires three to ten observations and a matching number of nonempty query lines. The top final match must already be fully visible. Earlier matches are visited backwards at score 0.065 or above, preserving missed row gaps. Distances are measured from the final anchor and divided by the actual row gap. The search radius is 44,000 characters per gap.

At least two estimates must lie within 4,400 characters of their median. The best order route must agree at its endpoint and cover every observation, unless the selected extent from the anchor is shorter than 4,400. A covered projected point blocks completion. The minimum accepted spacing sets the target. With at least 8,800 characters already visible to the right, reading continues from that edge. Otherwise the window is centered on the target. The window keeps only whole units, requires at least 4,400 new characters, rejects inactive records and must fit the hard cap.

## Delivery and switches

Selection merges touching intervals. Delivery coalesces overlapping intervals and expands classification demonstrations to complete input-label pairs. A single numbered line is emitted verbatim. Other fragments receive a `[source start:end]` tag and a newline. Fragments are joined by newlines. Three or more fragments may use a cached estimate during search. The final cost always uses the entire stripped, wrapped string with no automatic special tokens.

| Preset | Change relative to `full` |
| --- | --- |
| `initial` | Keep the learned proposals and the same soft target. Skip both completion checks. |
| `no-events` | Remove sequence alignment, event windows, secondary per-line lookups and event completion. |
| `no-relations` | Use unfiltered lexical postings, remove paths and recovery, and keep the event window's final inactive-record check. |
| `no-event-completion` | Keep event proposals and disable only the last event check. |
| `no-relation-completion` | Keep relationship proposals and disable only successor recovery. |

For fixed benchmark runs, set `PYTHONHASHSEED=42` before starting Python. A reusable selector is scoped to a single legal prefix. Rebuild it whenever the history changes.
