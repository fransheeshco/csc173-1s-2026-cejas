# Midterm Project Reflection

**Student** Francis Nelson M. Cejas

**Student ID** 2023-1209

My group built TRACERS to see if we could automatically generate charts for rhythm games. A chart tells players when to tap or hold notes as a song plays. Our prototype let users upload a song at 120 BPM and export a JSON chart they could play in Sonolus. We trained a PyTorch transformer from scratch on our chart dataset.

My main contribution was working on the audio encoding that prepared songs for the transformer. This was my first time trying to train a model, and I was disappointed when I realized my laptop didn’t have enough computing power to run the training. Joshua had the hardware to do it, so he handled training while I worked on audio preprocessing and researched ways to improve the model. I also looked into expanding our dataset, but we decided to use the original dataset because we had limited time left to train.

When someone uploads a song, the app converts the audio into spectrograms that show how its frequencies change over time. The preprocessing step also calculates where each short segment of audio falls within the beat. The transformer uses those features to predict when notes should appear and what type of notes to place. The app then saves those predictions as a JSON chart for Sonolus.

Our results varied from song to song. In some tests, the app exported a blank chart with no playable notes. On other songs, it placed notes that lined up well with the rhythm, although it generated mostly taps and rarely produced hold notes. This showed me that getting the timing right was only one part of making a playable chart. Since the app could export a file even when the chart was empty, I’d check that it contains notes and play through it in Sonolus before sharing it.

This project taught me how much computing power and training time affect what a team can try. Next time, I’d use a larger dataset and test a pretrained audio encoder. The studies I read made me curious whether a pretrained encoder could help the model choose more appropriate note types, especially hold notes. I’d compare both approaches on the same songs to see how often they produce blank charts, how well their notes line up with the music, and how often they generate holds. Working on audio preprocessing also helped me understand how a transformer goes from a song to a set of predictions. Presenting our work at COIL was another highlight. It was my first time presenting at an international conference, and I’m grateful I got to share that experience with my teammates.
