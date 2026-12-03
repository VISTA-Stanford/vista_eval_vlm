# The ask_ct arms' reader image: the task's optimizer image (Claude Code, python3, the viewer's packages) plus the
# readers' stdio MCP server, so the optimizer's own setup stays the notes climb's. Standard library only.
# Spec planning/vista_eval_vlm/2026-12-03-ask-ct-died-2yr-ct.md. Built by `ASK_CT=... run.py build-images`.
ARG BASE
FROM ${BASE}
COPY askct/mcp_askct.py askct/findings.json /opt/askct-mcp/
