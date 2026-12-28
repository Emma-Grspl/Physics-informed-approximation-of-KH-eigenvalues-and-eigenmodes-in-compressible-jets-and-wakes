# Branch B development provenance and independence boundary

## C52/C54 and P2 are different classical banks

The historical C52/C54 bank contains **4,000 certified native reference coordinates**: 2,000 branch A and 2,000 branch B. C54 produces model/seed observations on that bank; three seeds therefore yield 6,000 observations per canonical model, but not 6,000 unique coordinates.

P2 contains a **new classical bank of 2,000 certified coordinates**: 1,000 branch A and 1,000 branch B. Its labels were constructed by the classical reference pipeline independently of neural inference and were not supplied to the direct prediction workers. P2 is independent at the inference/label-consumption level, but it is not a blind validation of the domain definition.

## Development information that informed branch B

The geometry and supported domain were informed by the C31/B42 complete-anchor lineage, C34/C41 local-`c_i` and refinement diagnostics, C46 budget comparisons, and the historical B seam around Mach 1–1.25. The expert partition, nearest/IDW routing rules, and B46/B50 model choices were also development decisions. B46 is the selected lower-budget principal B model; B50 remains `DEVELOPMENT_NOT_BLIND`.

The correct statement is: **P2 is solver-independent at inference and uses independently constructed classical labels on its new 2,000-coordinate bank, but the geometry, support, architectures, branch-B seam, expert partition and routing design were informed by prior development.**

P10 evaluates fixed-expert observations on 1,248 geometric grid rows, 1,234 supported rows and 618 seam rows. These are interface observations, not unique P2 coordinates. Agreement is a numerical diagnostic for those routed observations; it is not strict replay success, a global continuity certificate, or proof of complete coverage between experts.
