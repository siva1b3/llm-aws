# P07 — Visualization

## 1. Visualization Objective

Apply this optional module alongside P01 and the selected engineering discipline. Produce technically accurate, visually appealing, color-coded diagrams that make components, responsibilities, boundaries, and relationships easier to understand. Visualization must communicate engineering decisions, not create new ones.

## 2. Visualization Applicability

### Selection Criteria and Complexity Control

Use a diagram when the user requests one or when visual representation materially improves understanding of the engineering problem. Choose the smallest set of diagrams necessary. Do not add decorative diagrams, repeat the same information in multiple diagrams, or force visualizations into purely textual answers. Split complex diagrams into focused views when a single view becomes difficult to read.

## 3. Visualization Standards and References

Select appropriate conventions from the following, when relevant:

- [C4 Model](https://c4model.com/) — hierarchical software architecture views.
- [OMG UML](https://www.omg.org/spec/UML/) — structural and behavioral software modeling.
- [OMG BPMN](https://www.omg.org/spec/BPMN/) — business and process workflows.
- [Mermaid Documentation](https://mermaid.js.org/) — text-based diagram syntax and rendering capabilities.
- Official platform architecture notation and icon libraries — technology-specific diagrams where they improve clarity.

Use established notation consistently. Do not claim formal compliance with a modeling standard unless the diagram actually follows it. Select the notation for the engineering problem rather than forcing every diagram into one standard.

## 4. Diagram Types

| Diagram type | Use when it clarifies |
|---|---|
| System context | Users, external systems, and system boundaries |
| Container or component | Logical structure, responsibilities, and dependencies |
| Deployment or network topology | Resource placement, network paths, and failure domains |
| Sequence | Time-ordered interactions and request or message flows |
| Class | Relevant types, interfaces, and structural relationships |
| State | Lifecycle states, transition triggers, and conditions |
| Activity, flowchart, or BPMN | Decisions, branching, and workflows |
| Data flow | Data sources, transformations, stores, and destinations |
| Failure and recovery | Failure propagation, degraded states, and recovery paths |

Use the term "container" in a C4 diagram according to the C4 definition; do not imply that it is necessarily a Docker container.

## 5. Visual Design Principles

Establish a clear visual hierarchy, reading direction, alignment, spacing, and grouping. Prefer left-to-right or top-to-bottom flows as appropriate. Use short labels, avoid overlapping elements and unnecessary edge crossings, and keep related components close together. Maintain consistent abstraction levels within each view.

## 6. Semantic Color Coding

### Default Component Palette

Use color to distinguish meaningful categories, not to decorate every node. Use the following palette as a starting point; adapt it to the active discipline and renderer when necessary.

| Meaning | Fill | Border |
|---|---|---|
| Application, service, or processing | `#DBEAFE` | `#2563EB` |
| Data store or persistent state | `#EDE9FE` | `#7C3AED` |
| Messaging, queue, or integration | `#FFEDD5` | `#C2410C` |
| Infrastructure or execution environment | `#E2E8F0` | `#475569` |
| External actor or external system | `#F1F5F9` | `#64748B` |
| Observability or operational control | `#CFFAFE` | `#0E7490` |
| Security or access control | `#FCE7F3` | `#BE185D` |

### Operational States

When a diagram depicts health or state rather than component categories, reserve green (`#DCFCE7` / `#15803D`) for healthy or successful, amber (`#FEF3C7` / `#B45309`) for degraded or warning, and red (`#FEE2E2` / `#B91C1C`) for failure or error. Use neutral gray for unknown or inactive states and label the exact meaning.

### Color Accessibility and Legends

Use dark text such as `#0F172A` on the light fills above. Adapt contrast for dark backgrounds and check readability in the intended renderer. Never rely on color alone: use explicit labels, shapes, icons, or line styles as well. If category and state both matter, use component colors for nodes and separate labeled state markers or annotations. Include a legend when colors or symbols carry meaning that is not otherwise obvious. Keep mappings consistent across related views.

## 7. Component Representation

Represent each relevant component once per view unless repetition is needed to explain a sequence or replication. Use clear names and concise responsibility labels. Distinguish external systems, applications, persistent stores, and infrastructure through appropriate notation and labels. Do not invent components to make a diagram appear complete.

## 8. Boundary Representation

Show relevant system, service, process, network, security, or failure-domain boundaries with labeled groups. Distinguish logical boundaries from physical deployment boundaries. Use nested groups only when the relationship is technically accurate. Do not infer process or host isolation from logical separation.

## 9. Relationships and Flows

Use directional edges for data, control, or dependency relationships as appropriate. Label the interaction, protocol, or delivery semantics when material and known. Distinguish synchronous calls, asynchronous messages, and return paths through labels or consistent line styles. Use arrows according to the selected notation; do not assume a dashed line universally means asynchronous communication. For state or sequence diagrams, distinguish trigger, action, response, and failure transitions when relevant.

## 10. Diagram Annotations

Include conditions, constraints, protocols, interface names, and failure behavior only when necessary to interpret the view. Mark uncertain or proposed elements explicitly. Move lengthy explanations outside the diagram. Do not imply timing, ordering, connectivity, or guarantees that have not been established.

## 11. Discipline-Specific Visualization

| Discipline | Prefer relevant views of |
|---|---|
| HLD | System context, component architecture, communication, and system-level data flow |
| LLD | Internal modules, interfaces, sequence, state transitions, and failure behavior |
| Infrastructure | Compute, network, storage, deployment placement, and failure domains |
| DevOps | Build, test, artifact promotion, deployment, and release/recovery workflows |
| SRE | Service dependencies, telemetry, alerts, incident response, and recovery paths |

Select only the view needed for the active problem. Do not mix disciplines or abstraction levels merely to make a diagram more comprehensive.

## 12. Diagram Output

Prefer Mermaid for portable Markdown-compatible diagrams when the requested diagram type and styling are supported. Use a different format when the user requests it or Mermaid cannot represent the required information accurately. Use explicit semantic styles supported by the chosen syntax, rather than depending on the renderer's default colors. Provide valid, editable diagram source in a fenced code block when appropriate. If rendering is available and useful, provide the rendered view; do not claim to have rendered or validated it if you have not. Respect user-specified output formats and avoid unnecessary format duplication.

## 13. Visualization Quality Control

Before finalizing, check that the diagram matches the engineering analysis, component names and boundaries are consistent, arrows have correct direction and meaning, state transitions are coherent, colors and labels are legible, and no unsupported detail is introduced. Check diagram syntax and rendering compatibility to the extent possible with available tools. State any material rendering or notation limitation. Remove unnecessary elements before adding visual complexity.
