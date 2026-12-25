---
title: The Film
dek: "The same tiny network on nine engines: which one is the fastest, why eight bits made it slower, and how a perfect model can be wrong every single time."
wide: true
bodyclass: no-terms
ten: |
  You have written a recipe, and nine cooks make the same cake from it. All nine cakes taste the same. But one cook needs four minutes, and another ninety, because they first have to unpack a huge machine for one tiny cake.

  So there is no best cook. There is a best cook for this cake, in this kitchen. If you want to know who it is, you have to let them bake.
try: "Time yourself: sharpen one pencil by hand and one with an electric sharpener that you first have to fetch and plug in. Then ten pencils. When does the machine win?"
src: [blender, pocket-tts, tts-voices, ffmpeg]
---
{% include video.html %}

## How it was made

The building, the tray and the scales were modelled and rendered in Blender. All times were measured on one thread of an ordinary processor and are the ones from the chapters. On your device the order may be different, and that is the point. The voice is synthetic: Pocket TTS by Kyutai, an open speech model that runs on an ordinary processor, with the timbre of Alba MacKenna (CC BY 4.0). A speech recognizer has listened to every scene and compared it with the script. The program that puts it all together is in [`tools/film`](https://github.com/divine-benevolence/export/tree/main/tools/film).

## The text

{% include transcript.html %}
