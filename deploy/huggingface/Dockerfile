# ShelfCast API on Hugging Face Spaces (Docker SDK).
# The Space only holds this file and README.md: the code is installed from the GitHub repo,
# so a "Factory rebuild" in the Space settings picks up your latest push.
FROM python:3.12-slim

# LightGBM needs the OpenMP runtime; git is used by pip to fetch the repo
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 git && rm -rf /var/lib/apt/lists/*

# Spaces run containers as user 1000
RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:$PATH"

RUN pip install --no-cache-dir --user "shelfcast[api] @ git+https://github.com/Pitou911/shelfcast.git"

EXPOSE 7860
CMD ["uvicorn", "shelfcast.api:app", "--host", "0.0.0.0", "--port", "7860", "--proxy-headers", "--forwarded-allow-ips", "*"]
