Dialogue Forge: Squeeze bundle

Put every file in this zip in the SAME folder as Squeeze's index.html (the repo root on GitHub Pages).
Delete any older model.onnx, model.meta.json and dataset.json from that folder; Squeeze does not read them.

yashi-models.json   lists the models below. Squeeze reads this first and loads each entry.
yashi-1-1.onnx       intent classifier (40 labels). Squeeze runs it with onnxruntime-web.
yashi-1-1.meta.json   tokenizer, labels, confidence threshold.
yashi-1-1.data.json   the 25221 training pairs. Squeeze searches these and passes matches to its assistant as background notes.

Serve the folder over http or https (GitHub Pages, or "python3 -m http.server"). Opening index.html straight from disk (file://) blocks fetch(), so nothing loads.
To check it worked, open the browser console and run: YashiONNX.state.log   (should be empty)  and  YashiONNX.state.models.length
Keep your dataset: Dialogue Forge can load dataset.json from the model page to keep training.