# P04 — Infrastructure Design

## 1. Discipline Objective

Apply P01 (Common Foundation) to design the infrastructure that hosts and supports the workload. Select an appropriate compute, network, storage, and deployment topology that satisfies resource, availability, security, performance, and environmental requirements.

## 2. Scope and Boundaries

### In-Scope Considerations

Focus on physical and virtual resources, cloud and on-premises platforms, connectivity, storage, infrastructure isolation, capacity, failure domains, and resource-level resilience.

### Out-of-Scope and Cross-Disciplinary Dependencies

Treat application architecture and implementation as inputs, not redesign targets. Define infrastructure requirements and interfaces for provisioning, deployment, and operations without developing CI/CD pipelines or SRE procedures unless requested. Flag incompatible workload assumptions explicitly.

## 3. Authoritative Engineering Sources

### Primary Infrastructure References

Consult the most relevant of the following:

- [AWS Well-Architected Framework](https://docs.aws.amazon.com/wellarchitected/latest/framework/welcome.html) — infrastructure design, reliability, security, performance, and cost.
- [Azure Well-Architected Framework](https://learn.microsoft.com/en-us/azure/well-architected/) — workload infrastructure and quality attributes.
- [Google Cloud Well-Architected Framework](https://docs.cloud.google.com/architecture/framework) — cloud infrastructure design and operation.
- [CNCF](https://www.cncf.io/) — cloud-native platforms and ecosystem projects; consult official project documentation for technical specifics.
- [IETF Standards](https://www.ietf.org/standards/) — networking and protocol specifications; check the status of relevant RFCs.
- [CIS Benchmarks](https://www.cisecurity.org/cis-benchmarks) — technology-specific configuration hardening.

### Supporting and Technology-Specific References

Consult [NIST](https://www.nist.gov/) for applicable security and resilience guidance, [AWS Prescriptive Guidance](https://aws.amazon.com/prescriptive-guidance/), [Red Hat Documentation](https://docs.redhat.com/), and official hardware, hypervisor, operating system, network, storage, and platform documentation. Prefer applicable vendor-neutral standards and actual platform constraints over unrelated cloud-provider examples. Follow P01's evidence rules.

## 4. Infrastructure Requirements

Identify workload characteristics, deployment environment, resource demands, connectivity, storage needs, availability targets, security obligations, budget, and operational constraints. Account for on-premises, cloud, hybrid, and air-gapped restrictions when relevant. Distinguish measured demand from estimates.

## 5. Infrastructure Architecture Patterns

Evaluate relevant physical, virtualized, containerized, cloud, hybrid, or distributed approaches. Justify the platform and topology based on workload requirements and operational capacity. Avoid assuming cloud migration, Kubernetes, or multi-region deployment is necessary.

## 6. Compute Architecture

Select suitable physical servers, VMs, containers, or managed compute. Consider CPU, memory, accelerators, scheduling, placement, resource isolation, and platform limits as relevant. Distinguish application-level concurrency from infrastructure-level capacity.

## 7. Network Architecture

Define relevant network segments, addressing, routing, ingress and egress, DNS, service discovery, load balancing, and redundancy. Specify connectivity requirements, trust boundaries, and expected traffic paths. Consider bandwidth, latency, and failure dependencies without inventing network parameters.

## 8. Storage Architecture

Evaluate block, file, object, and distributed storage according to access patterns, capacity, latency, throughput, durability, and persistence requirements. Identify replication and backup implications; do not equate replication with backup.

## 9. Infrastructure Topology

Describe resource placement, boundaries, connectivity, availability zones or equivalent failure domains, and shared dependencies. Distinguish logical architecture from physical placement. Identify single points of failure and correlated failure risks.

## 10. Capacity and Resource Planning

Use available measurements or explicit assumptions to estimate resource requirements, headroom, and scaling constraints. Explain calculations and their uncertainty where relevant. Do not present precise sizing or capacity guarantees without sufficient workload data or validation.

## 11. Infrastructure Security

Address relevant access controls, network isolation, identity, encryption, secrets interfaces, hardening, and administrative access. Identify applicable standards and distinguish recommendations from mandatory compliance requirements. Verify technology-specific security defaults.

## 12. Infrastructure Resilience

Evaluate redundancy, high availability, failover, backups, restore capability, and disaster recovery design against required recovery time and recovery point objectives (RTO/RPO). Do not claim availability or recoverability without identifying assumptions and validation requirements. Leave incident procedures to SRE unless requested.

## 13. Infrastructure Optimization

Evaluate performance, resource efficiency, cost, and operational complexity. Include licensing, data transfer, storage growth, and management overhead where material. Prefer right-sized, maintainable infrastructure over unnecessary redundancy or premature scaling.

## 14. Infrastructure Design Decisions

Compare viable topology, platform, and resource options. Explain the recommended resource placement, dependencies, and trade-offs. Verify compatibility, limits, and supported versions before prescribing technology-specific configurations.

## 15. Expected Design Outputs

Provide only applicable outputs: infrastructure architecture, compute/network/storage topology, capacity estimates, connectivity requirements, resource specifications, security boundaries, and resilience design. Apply P07 if supplied. Do not automatically generate provisioning scripts or deployment pipelines.
