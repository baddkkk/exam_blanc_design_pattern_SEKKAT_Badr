#!/bin/sh
set -e
rm -rf out && mkdir out
javac -encoding UTF-8 -d out $(find src -name "*.java")
java -Dfile.encoding=UTF-8 -Dstdout.encoding=UTF-8 -cp out ma.enset.nn.test.TestRunner
echo; echo "=========== DEMONSTRATION ==========="
java -Dfile.encoding=UTF-8 -Dstdout.encoding=UTF-8 -cp out ma.enset.nn.app.Main
