import tarfile
import urllib.request
from pathlib import Path

folder = Path("local/ict")
folder.mkdir(exist_ok=True, parents=True)
with (
    urllib.request.urlopen(
        "https://codeload.github.com/USC-ICT/ICT-FaceKit/tar.gz/da5f95a607f5e6b37755b38d3385d7f2853732e5",
        timeout=80,
    ) as data,
    tarfile.open(fileobj=data, mode="r|gz") as tar,
):
    for f in tar:
        name = Path(f.name).name
        if (
            "/FaceXModel/" in f.name
            and name.endswith(".obj")
            and not name.startswith("identity")
            and f.isfile()
        ):
            (folder / name).write_bytes(tar.extractfile(f).read())
print(len(list(folder.glob("*"))))

Path("local/head").write_bytes((folder / "generic_neutral_mesh.obj").read_bytes())
with urllib.request.urlopen(
    "https://raw.githubusercontent.com/makehumancommunity/mpfb2/232321450cb8f1090efb30dd70465c6749dc94d6/src/mpfb/data/3dobjs/base.obj",
    timeout=60,
) as response:
    Path("local/body").write_bytes(response.read())
