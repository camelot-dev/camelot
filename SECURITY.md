# Security Policy

## Supported versions

Security fixes are released for the latest minor version of Camelot only.

| Version | Supported |
| ------- | --------- |
| 2.2.x   | Yes       |
| < 2.2   | No        |

## Reporting a vulnerability

Please do not report security vulnerabilities through public GitHub issues,
discussions or pull requests.

Report them privately through GitHub's
[private vulnerability reporting](https://github.com/camelot-dev/camelot/security/advisories/new)
("Report a vulnerability" on the repository's Security tab).

Please include:

- the Camelot version, Python version and operating system
- the flavor, backend and options used (for example `flavor="lattice"`,
  `backend="ghostscript"`)
- a minimal PDF or script that reproduces the issue, if you can share one
- what an attacker can achieve (for example code execution, reading files,
  or excessive memory or CPU use)

## What to expect

Camelot is maintained by volunteers, so these are goals rather than guarantees:

- an acknowledgement within 7 days
- an initial assessment within 14 days
- a fix or mitigation, a GitHub security advisory and a CVE where
  appropriate, coordinated with you before anything is made public

We are happy to credit reporters in the advisory unless you prefer to stay
anonymous.

## Scope

Camelot parses PDFs that may come from untrusted sources. In scope are, for
example:

- code execution, file read or write, or network access triggered by a
  crafted PDF, URL or option value
- a crafted PDF that makes Camelot use unbounded memory or CPU
- vulnerabilities in how Camelot calls or configures its dependencies

Out of scope:

- vulnerabilities in a dependency itself (such as Ghostscript, pdfium,
  OpenCV, pandas or PyTorch) that Camelot does not make worse. Please report
  those to the dependency's maintainers.
- issues that need an attacker to already control the Python process, the
  environment or the local filesystem
