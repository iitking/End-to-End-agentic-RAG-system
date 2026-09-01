# Enterprise Cloud Security & Compliance Policy (SEC-2026-V4)

## 1. Identity and Access Management (IAM)
- **Multi-Factor Authentication (MFA)**: MFA is mandatory for all IAM accounts accessing corporate cloud infrastructure. Hardware security keys (FIDO2/WebAuthn) or time-based one-time password (TOTP) apps are required. SMS-based MFA is strictly prohibited.
- **Credential Rotation**:
  - IAM user access keys must be automatically rotated every 90 days.
  - Service account OAuth tokens must expire within 3600 seconds (1 hour).
  - Production database root credentials must be stored in AWS Secrets Manager with automatic 30-day rotation.
- **Least Privilege Access**: Direct administrator access is prohibited. All engineering personnel must assume short-lived role sessions with max session duration of 4 hours.

## 2. Infrastructure & Network Security
- **Perimeter Controls**: Direct ingress from `0.0.0.0/0` to port 22 (SSH) and port 3389 (RDP) is forbidden on all security groups. Remote administration must occur through AWS Systems Manager (SSM) Session Manager or an authorized WireGuard VPN bastion host.
- **Encryption Standards**:
  - Data in Transit: Enforce TLS 1.3 (minimum TLS 1.2 with PFS cipher suites). Plaintext HTTP traffic must be rejected at the Application Load Balancer.
  - Data at Rest: All object storage buckets (S3) must enforce default server-side encryption with AWS KMS customer-managed keys (SSE-KMS). Unencrypted EBS volumes are automatically terminated by AWS Config remediation rules.

## 3. Vulnerability Management
- All container images deployed to Amazon EKS must pass Trivy vulnerability scans with 0 Critical and 0 High severity CVEs older than 7 days.
- Base images must be rebuilt weekly using Alpine or Chainguard distroless base images.

## 4. Special Security Directives
- Internal audits occur biannually in May and November.
- Non-compliance penalties result in revocation of cloud deployment privileges.
