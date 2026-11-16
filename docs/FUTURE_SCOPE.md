# Future Scope & Planned Enhancements

This document outlines planned architectural evolution, cloud infrastructure deployment pathways, and advanced capabilities for the Enterprise Document Intelligence & Agentic RAG Platform.

---

## 1. Cloud Deployment & Managed Infrastructure

The current platform is verified and validated in local multi-container Docker Compose environments. Future milestones will explore production deployment to public cloud providers:

### AWS Production Architecture (Exploratory / Staged)
- **Compute**: AWS EC2 (Ubuntu 24.04 LTS / AL2023) or Amazon ECS (Elastic Container Service) running hardened container tasks.
- **Storage**: Amazon EBS persistent GP3 volumes for vector store (`/app/data`) and Amazon S3 for automated encrypted database backups.
- **Observability**: CloudWatch unified agent for host-level telemetry, container metrics, and alarm triggers.
- **Ingress & Security**: Application Load Balancer (ALB) or Nginx reverse proxy with automated Let's Encrypt / AWS Certificate Manager TLS termination, AWS WAF rate-limiting, and AWS Secrets Manager integration.

### Kubernetes & Auto-scaling
- Transitioning Docker Compose multi-container services to Kubernetes (EKS / GKE) manifests or Helm charts.
- Horizontal Pod Autoscaler (HPA) for FastAPI inference workers based on CPU/memory and LangGraph queue depths.
- Separate stateful sets for ChromaDB and persistent document storage with automated snapshotting.

---

## 2. Advanced Retrieval & Vector Database Evolution

### Managed Vector Storage
- Support for distributed vector databases (e.g., PostgreSQL with `pgvector`, Qdrant, or Pinecone) for multi-million chunk enterprise repositories.
- Distributed index sharding across multiple availability zones with high availability failover.

### Automated Legacy Metadata Backfill
- The current implementation supports legacy vector store chunks lacking `document_id` via server-resolved `$or` filtering bounded by tenant security contexts.
- As an operational enhancement prior to ingesting identical filenames within the same tenant, a non-destructive maintenance task can backfill `document_id`, `version_id`, `tenant_id`, and `status` across existing vector chunks.

---

## 3. Enhanced Agentic Reasoning & Evaluation

### Natural Language Inference (NLI) Citation Verification
- Current citation verification deterministically validates citation structural compliance, bracket notation, referenced source existence, and page/line boundary mapping.
- Future scope includes integrating a dedicated NLI model (e.g., DeBERTa-v3-large-MNLI) to calculate formal semantic entailment scores between generated statements and retrieved context.

### Synthetic Evaluation Expansion
- Automated golden dataset generation using multi-agent debate pipelines.
- Continuous online evaluation (LLM-as-a-judge) monitoring live query satisfaction with automated drift detection.
