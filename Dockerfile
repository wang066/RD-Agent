# RD-Agent development image (Linux, Python 3.10).
# Build:  docker build -t rdagent:dev .
# Enter:  docker compose run rdagent
FROM python:3.10-slim

# No .git inside the image, so setuptools-scm cannot detect the version.
ARG SETUPTOOLS_SCM_PRETEND_VERSION=0.8.0.dev32
# Optional pip mirror, e.g. --build-arg PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
ARG PIP_INDEX_URL=

ENV SETUPTOOLS_SCM_PRETEND_VERSION=${SETUPTOOLS_SCM_PRETEND_VERSION} \
    LITELLM_LOCAL_MODEL_COST_MAP=True \
    LITELLM_DROP_PARAMS=True

# git/build-essential: some deps need them; docker.io + docker-cli install only
# the client tools so the container can drive the host daemon through the mounted
# /var/run/docker.sock (RD-Agent scenarios spawn sub-containers; on Debian 13
# the docker CLI ships in the separate docker-cli package). rsync powers the
# entrypoint source sync (see docker-entrypoint.sh).
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      git curl ca-certificates procps build-essential docker.io docker-cli rsync \
 && rm -rf /var/lib/apt/lists/*

COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN chmod +x /usr/local/bin/docker-entrypoint.sh
ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]

WORKDIR /app/RD-Agent

# Install from a source snapshot. Editable mode makes site-packages point at
# /app/RD-Agent, so mounting the real repo over the same path at runtime
# serves the live code without reinstalling.
COPY pyproject.toml README.md requirements.txt ./
COPY requirements/ requirements/
COPY constraints/ constraints/
COPY rdagent/ rdagent/
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install ${PIP_INDEX_URL:+-i ${PIP_INDEX_URL}} -e . -c constraints/3.10.txt

# litellm 1.97.0 leaves the ChatCompletionReasoningSummaryTextBlock forward-ref
# unresolved in litellm.types.utils on Python 3.10, crashing every
# ModelResponse() construction ("Message is not fully defined"). Bind the symbol
# and rebuild the models eagerly so chat/embedding calls work.
RUN python - <<'EOF'
from pathlib import Path

p = Path("/usr/local/lib/python3.10/site-packages/litellm/types/utils.py")
src = p.read_text()
if "ChatCompletionReasoningSummaryTextBlock" not in src:
    p.write_text(
        src
        + """

# --- patch applied by rdagent image build ---
try:
    from litellm.types.llms.openai import ChatCompletionReasoningSummaryTextBlock  # noqa: E402,F401
except Exception:
    from typing import TypedDict

    class ChatCompletionReasoningSummaryTextBlock(TypedDict, total=False):  # noqa: E402,F401
        pass

try:
    Message.model_rebuild()
    ModelResponse.model_rebuild()
except Exception:
    pass
"""
    )
    print("litellm types/utils.py patched")
else:
    print("litellm already patched, skip")
EOF
