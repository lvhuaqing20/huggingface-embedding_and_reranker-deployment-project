from hf_deploy.runtime import configure_runtime

configure_runtime()

import os

import uvicorn


def main() -> None:
    host = os.environ.get("HOST", "0.0.0.0")
    # ModelArts/ModelEngine 自定义镜像常用默认端口为 8080；本地也可通过 PORT 覆盖
    port = int(os.environ.get("PORT", "8080"))
    uvicorn.run("hf_deploy.api:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
