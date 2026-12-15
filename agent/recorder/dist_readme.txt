TenetOne Recorder - Minecraft 1.8.9

1. Copy tenetone-recorder-agent.jar to C:\TenetOneRecorder\.
2. Minecraft Launcher -> Installations -> edit your 1.8.9 profile -> More Options -> JVM Arguments.
   Lunar: use the profile Custom JVM Arguments field, not Java Path/badlion-java-path.
3. Add this argument without deleting -Xmx:
   -javaagent:C:\TenetOneRecorder\tenetone-recorder-agent.jar
4. Launch Minecraft. A small "TenetOne recorder" window appears.
5. Join the server. Recording starts automatically when play begins.
6. Files are written to %USERPROFILE%\TenetOneRecordings.

Optional custom output directory:
   -javaagent:C:\TenetOneRecorder\tenetone-recorder-agent.jar="dir=C:\MCRecordings;ui=true;record=true"
