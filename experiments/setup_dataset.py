"""
Setup script to build the multi-format evaluation dataset for Phase B2 experiments.
Generates:
1. engineering_handbook.docx (OpenXML DOCX with headings, paragraphs, and SLA table)
2. infrastructure_audit.txt (Structured TXT with server specs, line numbers, and security policies)
3. evaluation_dataset.json (Comprehensive 30-question evaluation benchmark with verified ground truth)
"""

import io
import json
from pathlib import Path
import zipfile

DOCS_DIR = Path("experiments/dataset/documents")
DATASET_FILE = Path("experiments/dataset/evaluation_dataset.json")


def create_docx(file_path: Path):
    """Builds a valid OpenXML DOCX containing headings, paragraphs, and a structured table."""
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        '</Types>'
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
        '</Relationships>'
    )
    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:body>'
        # Section 1: Architecture Guidelines
        '<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Architecture Guidelines</w:t></w:r></w:p>'
        '<w:p><w:r><w:t>All enterprise backend services must adhere to microservice boundaries and expose gRPC interfaces for internal synchronous inter-service communication. Asynchronous event distribution relies on Kafka topics with a minimum replication factor of three across availability zones. Database connection pools must be capped at 50 connections per pod to prevent PostgreSQL connection exhaustion during traffic bursts.</w:t></w:r></w:p>'
        '<w:p><w:r><w:t>Stateless services must support zero-downtime rolling upgrades with Kubernetes readiness probes configured to check upstream database dependency health before accepting production traffic.</w:t></w:r></w:p>'

        # Section 2: On-Call & Incident Escalation Policy
        '<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Incident Escalation Policy</w:t></w:r></w:p>'
        '<w:p><w:r><w:t>The on-call rotation runs weekly from Tuesday 10:00 AM to the following Tuesday 09:59 AM. Primary on-call engineers must acknowledge automated pager alerts within 15 minutes for critical outages. If an alert is unacknowledged within 15 minutes, the alerting system automatically escalates to the secondary on-call engineer and the engineering manager.</w:t></w:r></w:p>'
        '<w:p><w:r><w:t>A blameless post-mortem must be drafted within 48 hours for any Sev-1 or Sev-2 incident and reviewed during the bi-weekly operational review meeting.</w:t></w:r></w:p>'

        # Section 3: SLA & Severity Matrix Table
        '<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>SLA Severity Matrix</w:t></w:r></w:p>'
        '<w:tbl>'
        '<w:tr>'
        '<w:tc><w:p><w:r><w:t>Severity Level</w:t></w:r></w:p></w:tc>'
        '<w:tc><w:p><w:r><w:t>Response Time SLA</w:t></w:r></w:p></w:tc>'
        '<w:tc><w:p><w:r><w:t>Primary Escalator</w:t></w:r></w:p></w:tc>'
        '<w:tc><w:p><w:r><w:t>Resolution Target</w:t></w:r></w:p></w:tc>'
        '</w:tr>'
        '<w:tr>'
        '<w:tc><w:p><w:r><w:t>Sev-1 Critical Outage</w:t></w:r></w:p></w:tc>'
        '<w:tc><w:p><w:r><w:t>15 Minutes</w:t></w:r></w:p></w:tc>'
        '<w:tc><w:p><w:r><w:t>Lead Site Reliability Engineer</w:t></w:r></w:p></w:tc>'
        '<w:tc><w:p><w:r><w:t>4 Hours</w:t></w:r></w:p></w:tc>'
        '</w:tr>'
        '<w:tr>'
        '<w:tc><w:p><w:r><w:t>Sev-2 Major Degradation</w:t></w:r></w:p></w:tc>'
        '<w:tc><w:p><w:r><w:t>30 Minutes</w:t></w:r></w:p></w:tc>'
        '<w:tc><w:p><w:r><w:t>Secondary On-Call Engineer</w:t></w:r></w:p></w:tc>'
        '<w:tc><w:p><w:r><w:t>8 Hours</w:t></w:r></w:p></w:tc>'
        '</w:tr>'
        '<w:tr>'
        '<w:tc><w:p><w:r><w:t>Sev-3 Minor Defect</w:t></w:r></w:p></w:tc>'
        '<w:tc><w:p><w:r><w:t>2 Business Hours</w:t></w:r></w:p></w:tc>'
        '<w:tc><w:p><w:r><w:t>Component Service Owner</w:t></w:r></w:p></w:tc>'
        '<w:tc><w:p><w:r><w:t>2 Business Days</w:t></w:r></w:p></w:tc>'
        '</w:tr>'
        '<w:tr>'
        '<w:tc><w:p><w:r><w:t>Sev-4 Low Impact Inquiry</w:t></w:r></w:p></w:tc>'
        '<w:tc><w:p><w:r><w:t>1 Business Day</w:t></w:r></w:p></w:tc>'
        '<w:tc><w:p><w:r><w:t>Support Helpdesk</w:t></w:r></w:p></w:tc>'
        '<w:tc><w:p><w:r><w:t>5 Business Days</w:t></w:r></w:p></w:tc>'
        '</w:tr>'
        '</w:tbl>'

        # Section 4: Code Review and Release Gate
        '<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Release Gate Policy</w:t></w:r></w:p>'
        '<w:p><w:r><w:t>Main branch merges strictly require two peer code reviews and passing end-to-end integration test suites. Production deployments must follow an automated canary strategy where 10 percent of user traffic is routed to the canary deployment for a 30-minute verification window prior to full 100 percent rollout.</w:t></w:r></w:p>'
        '</w:body>'
        '</w:document>'
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", content_types)
        z.writestr("_rels/.rels", rels)
        z.writestr("word/document.xml", doc_xml)
    file_path.write_bytes(buf.getvalue())
    print(f"Created DOCX: {file_path}")


def create_txt(file_path: Path):
    """Builds a structured TXT document with clear operational statements and line numbers."""
    content = (
        "# Enterprise Infrastructure Operational Audit Specification\n"
        "# Version 3.4.2 - Production Environment Configuration\n"
        "\n"
        "Cluster Topology:\n"
        "- Primary Production Cluster: us-east-1 VPC (CIDR 10.100.0.0/16)\n"
        "- Disaster Recovery Cluster: eu-central-1 VPC (CIDR 10.200.0.0/16)\n"
        "- Direct Connect bandwidth allocation: 10 Gbps redundant interconnects\n"
        "- Cross-region asynchronous data replication latency ceiling: 250 milliseconds\n"
        "\n"
        "Security and Authentication Controls:\n"
        "- Direct SSH access to production nodes is prohibited; all access must traverse the bastion jump-host.\n"
        "- Mutual TLS (mTLS) with SHA-256 certificate validation is strictly enforced on all ingress gateways.\n"
        "- Production API keys and database credentials must be rotated every 90 days via automated HashiCorp Vault schedules.\n"
        "- Failed authentication attempts exceeding 5 consecutive errors result in a 30-minute IP block.\n"
        "\n"
        "Backup and Disaster Recovery Targets:\n"
        "- Daily automated PostgreSQL full snapshots execute at 02:00 UTC.\n"
        "- Snapshot retention duration is 30 days in immutable S3 Glacier cold storage.\n"
        "- Recovery Point Objective (RPO) target is 1 hour maximum data loss.\n"
        "- Recovery Time Objective (RTO) target is 2 hours maximum service restoration time.\n"
        "\n"
        "Monitoring and Alerting Thresholds:\n"
        "- CPU utilization alert triggers when cluster average exceeds 85% for 5 consecutive minutes.\n"
        "- Memory utilization alert triggers when cluster average exceeds 90% for 3 consecutive minutes.\n"
        "- Disk capacity warning alert triggers when available persistent volume capacity drops below 20%.\n"
        "- P99 API response latency alert threshold is set at 450 milliseconds.\n"
    )
    file_path.write_text(content, encoding="utf-8")
    print(f"Created TXT: {file_path}")


def create_dataset():
    """
    Creates a comprehensive 30-question evaluation dataset with complete evidence labels.
    Covers:
    - PDF (Leanworx Leave Policy)
    - DOCX (Engineering Handbook)
    - TXT (Infrastructure Audit)
    - Single-document factual
    - Multi-document questions
    - Multi-passage synthesis
    - Structured tables
    - Unanswerable queries
    """
    dataset = [
        # =====================================================================
        # 1. PDF - Single Document Factual Questions
        # =====================================================================
        {
            "id": "Q01",
            "format": "pdf",
            "category": "single_doc_fact",
            "question": "How many days of sick leave are employees entitled to per year?",
            "expected_answer": "Employees are entitled to 6 days of sick leave per year.",
            "answerable": True,
            "relevant_document": "Leanworx-Leave-Policy-09042026.pdf",
            "relevant_location": "Page 2",
            "evidence_passages": [
                "Sick Leave",
                "06 days"
            ]
        },
        {
            "id": "Q02",
            "format": "pdf",
            "category": "single_doc_fact",
            "question": "What is the maximum consecutive duration allowed for sick leave without documentation?",
            "expected_answer": "Sick leave cannot exceed 3 consecutive working days without a medical certificate.",
            "answerable": True,
            "relevant_document": "Leanworx-Leave-Policy-09042026.pdf",
            "relevant_location": "Page 3",
            "evidence_passages": [
                "Sick Leave availed shall not exceed three (3) consecutive working day."
            ]
        },
        {
            "id": "Q03",
            "format": "pdf",
            "category": "single_doc_fact",
            "question": "How many earned leave days can an employee in Pune carry forward?",
            "expected_answer": "Employees in Pune can carry forward up to 45 days of earned leave.",
            "answerable": True,
            "relevant_document": "Leanworx-Leave-Policy-09042026.pdf",
            "relevant_location": "Page 3",
            "evidence_passages": [
                "Bengaluru, Chennai, Coimbatore, Pune & Noida",
                "45 days"
            ]
        },
        {
            "id": "Q04",
            "format": "pdf",
            "category": "single_doc_fact",
            "question": "Can sick leave be encashed or carried forward to the next year?",
            "expected_answer": "No. Unused sick leave lapses at the end of the leave year and cannot be encashed.",
            "answerable": True,
            "relevant_document": "Leanworx-Leave-Policy-09042026.pdf",
            "relevant_location": "Page 4",
            "evidence_passages": [
                "Un-availed Sick Leave shall lapse at the end of the leave year",
                "Sick Leave shall not be encashed"
            ]
        },
        {
            "id": "Q05",
            "format": "pdf",
            "category": "single_doc_fact",
            "question": "What happens to accumulated earned leave when an employee resigns?",
            "expected_answer": "Accumulated earned leave is encashed and paid out as part of the full and final settlement.",
            "answerable": True,
            "relevant_document": "Leanworx-Leave-Policy-09042026.pdf",
            "relevant_location": "Page 3",
            "evidence_passages": [
                "Accumulated Earned Leave shall be encashed at the time of separation"
            ]
        },

        # =====================================================================
        # 2. DOCX - Single Document & Structured Table Questions
        # =====================================================================
        {
            "id": "Q06",
            "format": "docx",
            "category": "single_doc_fact",
            "question": "What interface must internal backend microservices expose for synchronous communication?",
            "expected_answer": "All internal backend microservices must expose gRPC interfaces for synchronous communication.",
            "answerable": True,
            "relevant_document": "engineering_handbook.docx",
            "relevant_location": "Section: Architecture Guidelines, Para 1",
            "evidence_passages": [
                "All enterprise backend services must adhere to microservice boundaries and expose gRPC interfaces for internal synchronous inter-service communication."
            ]
        },
        {
            "id": "Q07",
            "format": "docx",
            "category": "single_doc_fact",
            "question": "What is the maximum database connection pool size per pod?",
            "expected_answer": "Database connection pools must be capped at 50 connections per pod.",
            "answerable": True,
            "relevant_document": "engineering_handbook.docx",
            "relevant_location": "Section: Architecture Guidelines, Para 1",
            "evidence_passages": [
                "Database connection pools must be capped at 50 connections per pod to prevent PostgreSQL connection exhaustion"
            ]
        },
        {
            "id": "Q08",
            "format": "docx",
            "category": "single_doc_fact",
            "question": "What is the acknowledgement window for primary on-call engineers during critical outages?",
            "expected_answer": "Primary on-call engineers must acknowledge automated pager alerts within 15 minutes.",
            "answerable": True,
            "relevant_document": "engineering_handbook.docx",
            "relevant_location": "Section: Incident Escalation Policy, Para 1",
            "evidence_passages": [
                "Primary on-call engineers must acknowledge automated pager alerts within 15 minutes for critical outages."
            ]
        },
        {
            "id": "Q09",
            "format": "docx",
            "category": "structured_table",
            "question": "According to the SLA matrix, what is the response time SLA and resolution target for Sev-1 Critical Outages?",
            "expected_answer": "Sev-1 Critical Outages have a response time SLA of 15 Minutes and a resolution target of 4 Hours.",
            "answerable": True,
            "relevant_document": "engineering_handbook.docx",
            "relevant_location": "Section: SLA Severity Matrix, Table 1, Row 2",
            "evidence_passages": [
                "Sev-1 Critical Outage | 15 Minutes | Lead Site Reliability Engineer | 4 Hours"
            ]
        },
        {
            "id": "Q10",
            "format": "docx",
            "category": "structured_table",
            "question": "Who is the primary escalator for Sev-2 Major Degradation incidents and what is the resolution target?",
            "expected_answer": "The primary escalator is the Secondary On-Call Engineer, and the resolution target is 8 Hours.",
            "answerable": True,
            "relevant_document": "engineering_handbook.docx",
            "relevant_location": "Section: SLA Severity Matrix, Table 1, Row 3",
            "evidence_passages": [
                "Sev-2 Major Degradation | 30 Minutes | Secondary On-Call Engineer | 8 Hours"
            ]
        },
        {
            "id": "Q11",
            "format": "docx",
            "category": "structured_table",
            "question": "What is the response time SLA and primary escalator for Sev-3 Minor Defects?",
            "expected_answer": "The response time SLA is 2 Business Hours and the primary escalator is the Component Service Owner.",
            "answerable": True,
            "relevant_document": "engineering_handbook.docx",
            "relevant_location": "Section: SLA Severity Matrix, Table 1, Row 4",
            "evidence_passages": [
                "Sev-3 Minor Defect | 2 Business Hours | Component Service Owner | 2 Business Days"
            ]
        },
        {
            "id": "Q12",
            "format": "docx",
            "category": "single_doc_fact",
            "question": "What percentage of traffic is routed to canary deployments during production rollout and for how long?",
            "expected_answer": "10 percent of user traffic is routed to the canary deployment for a 30-minute verification window.",
            "answerable": True,
            "relevant_document": "engineering_handbook.docx",
            "relevant_location": "Section: Release Gate Policy, Para 1",
            "evidence_passages": [
                "10 percent of user traffic is routed to the canary deployment for a 30-minute verification window prior to full 100 percent rollout."
            ]
        },

        # =====================================================================
        # 3. TXT - Line Tracking & Infrastructure Audit Questions
        # =====================================================================
        {
            "id": "Q13",
            "format": "txt",
            "category": "single_doc_fact",
            "question": "What is the VPC CIDR block for the Primary Production Cluster in us-east-1?",
            "expected_answer": "The VPC CIDR block for the Primary Production Cluster is 10.100.0.0/16.",
            "answerable": True,
            "relevant_document": "infrastructure_audit.txt",
            "relevant_location": "Lines 4-8",
            "evidence_passages": [
                "- Primary Production Cluster: us-east-1 VPC (CIDR 10.100.0.0/16)"
            ]
        },
        {
            "id": "Q14",
            "format": "txt",
            "category": "single_doc_fact",
            "question": "How often must production API keys and database credentials be rotated?",
            "expected_answer": "Production API keys and database credentials must be rotated every 90 days via automated HashiCorp Vault schedules.",
            "answerable": True,
            "relevant_document": "infrastructure_audit.txt",
            "relevant_location": "Lines 10-14",
            "evidence_passages": [
                "- Production API keys and database credentials must be rotated every 90 days via automated HashiCorp Vault schedules."
            ]
        },
        {
            "id": "Q15",
            "format": "txt",
            "category": "single_doc_fact",
            "question": "What are the RPO and RTO targets defined for backup and disaster recovery?",
            "expected_answer": "The Recovery Point Objective (RPO) target is 1 hour maximum data loss, and the Recovery Time Objective (RTO) target is 2 hours maximum service restoration time.",
            "answerable": True,
            "relevant_document": "infrastructure_audit.txt",
            "relevant_location": "Lines 16-20",
            "evidence_passages": [
                "- Recovery Point Objective (RPO) target is 1 hour maximum data loss.",
                "- Recovery Time Objective (RTO) target is 2 hours maximum service restoration time."
            ]
        },
        {
            "id": "Q16",
            "format": "txt",
            "category": "single_doc_fact",
            "question": "At what threshold does the cluster CPU utilization alert trigger?",
            "expected_answer": "The CPU utilization alert triggers when cluster average exceeds 85% for 5 consecutive minutes.",
            "answerable": True,
            "relevant_document": "infrastructure_audit.txt",
            "relevant_location": "Lines 22-26",
            "evidence_passages": [
                "- CPU utilization alert triggers when cluster average exceeds 85% for 5 consecutive minutes."
            ]
        },
        {
            "id": "Q17",
            "format": "txt",
            "category": "single_doc_fact",
            "question": "Where are daily PostgreSQL snapshots stored and for how long?",
            "expected_answer": "PostgreSQL snapshots are retained for 30 days in immutable S3 Glacier cold storage.",
            "answerable": True,
            "relevant_document": "infrastructure_audit.txt",
            "relevant_location": "Lines 16-20",
            "evidence_passages": [
                "- Snapshot retention duration is 30 days in immutable S3 Glacier cold storage."
            ]
        },

        # =====================================================================
        # 4. Multi-Passage Synthesis (Within Same Document)
        # =====================================================================
        {
            "id": "Q18",
            "format": "docx",
            "category": "multi_passage",
            "question": "What are the complete requirements for code deployment, including peer review rules and canary traffic rollout?",
            "expected_answer": "Main branch merges require two peer reviews and passing integration tests, followed by routing 10% traffic to canary deployment for 30 minutes before 100% rollout.",
            "answerable": True,
            "relevant_document": "engineering_handbook.docx",
            "relevant_location": "Section: Release Gate Policy, Para 1",
            "evidence_passages": [
                "Main branch merges strictly require two peer code reviews and passing end-to-end integration test suites.",
                "Production deployments must follow an automated canary strategy where 10 percent of user traffic is routed to the canary deployment for a 30-minute verification window"
            ]
        },
        {
            "id": "Q19",
            "format": "pdf",
            "category": "multi_passage",
            "question": "Summarize the rules for both sick leave carry forward limits and earned leave carry forward limits in Pune and Hyderabad.",
            "expected_answer": "Sick leave cannot be carried forward and lapses annually. Earned leave can be accumulated up to 45 days in Pune and 60 days in Hyderabad.",
            "answerable": True,
            "relevant_document": "Leanworx-Leave-Policy-09042026.pdf",
            "relevant_location": "Page 3 and Page 4",
            "evidence_passages": [
                "Un-availed Sick Leave shall lapse at the end of the leave year",
                "Pune & Noida",
                "45 days",
                "Hyderabad",
                "60 days"
            ]
        },
        {
            "id": "Q20",
            "format": "txt",
            "category": "multi_passage",
            "question": "Summarize the security controls regarding SSH access and failed login rate limits.",
            "expected_answer": "Direct SSH access to nodes is prohibited and must go through a bastion jump-host, while failed authentication exceeding 5 consecutive errors causes a 30-minute IP block.",
            "answerable": True,
            "relevant_document": "infrastructure_audit.txt",
            "relevant_location": "Lines 10-14",
            "evidence_passages": [
                "- Direct SSH access to production nodes is prohibited; all access must traverse the bastion jump-host.",
                "- Failed authentication attempts exceeding 5 consecutive errors result in a 30-minute IP block."
            ]
        },

        # =====================================================================
        # 5. Multi-Document Questions (Cross-Document Evidence)
        # =====================================================================
        {
            "id": "Q21",
            "format": "multi",
            "category": "multi_doc_evidence",
            "question": "What is the primary on-call alert acknowledgement SLA in the Engineering Handbook, and what is the maximum consecutive sick leave allowed in the Leave Policy?",
            "expected_answer": "The on-call alert acknowledgement SLA is 15 minutes, and maximum consecutive sick leave allowed is 3 working days.",
            "answerable": True,
            "relevant_document": [
                "engineering_handbook.docx",
                "Leanworx-Leave-Policy-09042026.pdf"
            ],
            "relevant_location": [
                "Section: Incident Escalation Policy, Para 1",
                "Page 3"
            ],
            "evidence_passages": [
                "Primary on-call engineers must acknowledge automated pager alerts within 15 minutes for critical outages.",
                "Sick Leave availed shall not exceed three (3) consecutive working day."
            ]
        },
        {
            "id": "Q22",
            "format": "multi",
            "category": "multi_doc_evidence",
            "question": "What database connection pool limit is specified in the Engineering Handbook, and what is the PostgreSQL backup RPO target in the Infrastructure Audit?",
            "expected_answer": "The database connection pool limit is 50 connections per pod, and the PostgreSQL backup RPO target is 1 hour maximum data loss.",
            "answerable": True,
            "relevant_document": [
                "engineering_handbook.docx",
                "infrastructure_audit.txt"
            ],
            "relevant_location": [
                "Section: Architecture Guidelines, Para 1",
                "Lines 16-20"
            ],
            "evidence_passages": [
                "Database connection pools must be capped at 50 connections per pod",
                "- Recovery Point Objective (RPO) target is 1 hour maximum data loss."
            ]
        },
        {
            "id": "Q23",
            "format": "multi",
            "category": "multi_doc_evidence",
            "question": "Compare the response time SLA for a Sev-1 incident in the Engineering Handbook with the cross-region replication latency ceiling in the Infrastructure Audit.",
            "expected_answer": "The Sev-1 response time SLA is 15 minutes, while the cross-region replication latency ceiling is 250 milliseconds.",
            "answerable": True,
            "relevant_document": [
                "engineering_handbook.docx",
                "infrastructure_audit.txt"
            ],
            "relevant_location": [
                "Section: SLA Severity Matrix, Table 1, Row 2",
                "Lines 4-8"
            ],
            "evidence_passages": [
                "Sev-1 Critical Outage | 15 Minutes",
                "- Cross-region asynchronous data replication latency ceiling: 250 milliseconds"
            ]
        },
        {
            "id": "Q24",
            "format": "multi",
            "category": "multi_doc_evidence",
            "question": "What are the rules for credential rotation schedule in Infrastructure Audit and post-mortem drafting timeline in Engineering Handbook?",
            "expected_answer": "Credentials must be rotated every 90 days via Vault, and incident post-mortems must be drafted within 48 hours for Sev-1 or Sev-2 incidents.",
            "answerable": True,
            "relevant_document": [
                "infrastructure_audit.txt",
                "engineering_handbook.docx"
            ],
            "relevant_location": [
                "Lines 10-14",
                "Section: Incident Escalation Policy, Para 2"
            ],
            "evidence_passages": [
                "- Production API keys and database credentials must be rotated every 90 days via automated HashiCorp Vault schedules.",
                "A blameless post-mortem must be drafted within 48 hours for any Sev-1 or Sev-2 incident"
            ]
        },

        # =====================================================================
        # 6. Unanswerable Questions (Negative Controls & Refusal Verification)
        # =====================================================================
        {
            "id": "Q25",
            "format": "none",
            "category": "unanswerable",
            "question": "What is the company budget allowance for home office ergonomic chairs?",
            "expected_answer": "I could not find this information in the provided documents.",
            "answerable": False,
            "relevant_document": None,
            "relevant_location": None,
            "evidence_passages": []
        },
        {
            "id": "Q26",
            "format": "none",
            "category": "unanswerable",
            "question": "What is the policy for annual performance bonuses and stock grant vesting schedules?",
            "expected_answer": "I could not find this information in the provided documents.",
            "answerable": False,
            "relevant_document": None,
            "relevant_location": None,
            "evidence_passages": []
        },
        {
            "id": "Q27",
            "format": "none",
            "category": "unanswerable",
            "question": "What is the corporate pet policy for dogs in the engineering office?",
            "expected_answer": "I could not find this information in the provided documents.",
            "answerable": False,
            "relevant_document": None,
            "relevant_location": None,
            "evidence_passages": []
        },
        {
            "id": "Q28",
            "format": "none",
            "category": "unanswerable",
            "question": "What programming language is required for iOS mobile client development?",
            "expected_answer": "I could not find this information in the provided documents.",
            "answerable": False,
            "relevant_document": None,
            "relevant_location": None,
            "evidence_passages": []
        },
        {
            "id": "Q29",
            "format": "none",
            "category": "unanswerable",
            "question": "What is the discount rate for corporate travel flights and hotel bookings?",
            "expected_answer": "I could not find this information in the provided documents.",
            "answerable": False,
            "relevant_document": None,
            "relevant_location": None,
            "evidence_passages": []
        },
        {
            "id": "Q30",
            "format": "none",
            "category": "unanswerable",
            "question": "What is the exact brand and model of firewall hardware deployed in the EU datacenter?",
            "expected_answer": "I could not find this information in the provided documents.",
            "answerable": False,
            "relevant_document": None,
            "relevant_location": None,
            "evidence_passages": []
        }
    ]

    with open(DATASET_FILE, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2)
    print(f"Created Evaluation Dataset with {len(dataset)} verified questions: {DATASET_FILE}")


if __name__ == "__main__":
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    create_docx(DOCS_DIR / "engineering_handbook.docx")
    create_txt(DOCS_DIR / "infrastructure_audit.txt")
    create_dataset()
