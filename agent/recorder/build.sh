#!/bin/sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
DEPS=${NETTY_DIR:-/tmp/java-deps/root/usr/share/java}
JAVASSIST=${JAVASSIST_JAR:-$ROOT/lib/javassist.jar}
rm -rf "$ROOT/build" "$ROOT/dist"
mkdir -p "$ROOT/build/classes" "$ROOT/dist"
javac --release 8 -encoding UTF-8 \
  -cp "$JAVASSIST:$DEPS/netty-buffer.jar:$DEPS/netty-codec.jar:$DEPS/netty-common.jar:$DEPS/netty-handler.jar:$DEPS/netty-resolver.jar:$DEPS/netty-transport.jar" \
  -d "$ROOT/build/classes" $(find "$ROOT/src" -name '*.java' | sort)
# Only Javassist is bundled for instrumentation. Netty stays outside: the game supplies it.
(cd "$ROOT/build/classes" && jar xf "$JAVASSIST")
find "$ROOT/build/classes" -name 'module-info.class' -delete
jar cfm "$ROOT/dist/tenetone-recorder-agent.jar" "$ROOT/manifest.mf" -C "$ROOT/build/classes" .
echo "$ROOT/dist/tenetone-recorder-agent.jar"
