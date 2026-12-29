"""Build a private APK using JDK 21 and Android build-tools 35."""
import contextlib
import ipaddress
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

src = Path(__file__).resolve().parent
sdk, jdk, store, dest = map(lambda p: Path(p).resolve(), sys.argv[1:5])
host = str(ipaddress.IPv4Address(sys.argv[5]))
if ipaddress.ip_address(host) not in ipaddress.ip_network("100.64.0.0/10"):
    raise ValueError("Tailnet IPv4 required")
bt = sdk / "android-15"
api = sdk / "android-35/android.jar"
java = jdk / "bin/java.exe"
assert os.environ.get("DRAGON_SIGN_PASS")


def run(*args):
    subprocess.run(args, check=True)


with tempfile.TemporaryDirectory() as folder, contextlib.chdir(folder):
    shutil.copy(api, 'android.jar')
    shutil.copytree(src / "res", "res")
    shutil.copy(src.parent / "cloud/mobile/icon192.png", "res/drawable/dragon.png")
    for file in ["MainActivity.java", "WatchService.java", "res/xml/network.xml"]:
        Path(file).write_text((src / file).read_text("utf8").replace("PRIVATE_HOST", host), "utf8")
    run(bt/"aapt2.exe","compile","--dir","res","-o","res.zip")
    run(bt/"aapt2.exe","link","-I","android.jar","--manifest",src/"AndroidManifest.xml","-o","base.apk","res.zip")
    run(jdk/"bin/javac.exe","-encoding","UTF-8","--release","8","-classpath",api,"-d","classes","MainActivity.java","WatchService.java")
    run(jdk/"bin/jar.exe","cf","app.jar","-C","classes",".")
    Path("dex").mkdir()
    run(java,"-cp",bt/"lib/d8.jar","com.android.tools.r8.D8","--min-api","26","--lib",api,"--output","dex","app.jar")
    with zipfile.ZipFile("base.apk","a") as z:
        z.write("dex/classes.dex","classes.dex")
    run(bt/"zipalign.exe","-f","4","base.apk","aligned.apk")
    if not store.exists():
        run(jdk/"bin/keytool.exe","-genkeypair","-keystore",store,"-storetype","PKCS12","-alias","dragon",
            "-keyalg","RSA","-keysize","3072","-validity","10000","-dname","CN=Dragon Private","-storepass:env","DRAGON_SIGN_PASS")
    signer = java,"-jar",bt/"lib/apksigner.jar"
    run(*signer,"sign","--ks",store,"--ks-pass","env:DRAGON_SIGN_PASS","--out","signed.apk","aligned.apk")
    run(*signer,"verify","--verbose","signed.apk")
    run(bt/"zipalign.exe","-c","4","signed.apk")
    shutil.copy("signed.apk",dest)
