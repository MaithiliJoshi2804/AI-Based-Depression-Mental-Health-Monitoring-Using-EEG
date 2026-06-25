package com.eegdepression.app

import android.content.Context
import android.graphics.Bitmap
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.support.common.FileUtil
import org.tensorflow.lite.support.image.TensorImage
import org.tensorflow.lite.support.image.ops.ResizeOp
import org.tensorflow.lite.support.image.ImageProcessor
import java.nio.MappedByteBuffer

/**
 * EEGClassifier
 *
 * Minimal wrapper around a TensorFlow Lite Interpreter for running
 * on-device EEG depression classification.
 *
 * Expects a quantized model (eeg_depression_model.tflite) bundled in
 * app/src/main/assets/, taking a 224x224x3 spectrogram image as input
 * and returning probabilities for ["Non-Depressed", "Depressed"].
 */
class EEGClassifier(context: Context, modelFileName: String = "eeg_depression_model.tflite") {

    private val interpreter: Interpreter
    private val inputSize = 224
    private val labels = listOf("Non-Depressed", "Depressed")

    init {
        val modelBuffer: MappedByteBuffer = FileUtil.loadMappedFile(context, modelFileName)
        interpreter = Interpreter(modelBuffer)
    }

    /**
     * Runs inference on a spectrogram bitmap and returns the predicted
     * label along with the model's confidence score.
     */
    fun classify(spectrogramBitmap: Bitmap): Pair<String, Float> {
        val imageProcessor = ImageProcessor.Builder()
            .add(ResizeOp(inputSize, inputSize, ResizeOp.ResizeMethod.BILINEAR))
            .build()

        var tensorImage = TensorImage(org.tensorflow.lite.DataType.FLOAT32)
        tensorImage.load(spectrogramBitmap)
        tensorImage = imageProcessor.process(tensorImage)

        val output = Array(1) { FloatArray(labels.size) }
        interpreter.run(tensorImage.buffer, output)

        val probabilities = output[0]
        val predictedIndex = probabilities.indices.maxByOrNull { probabilities[it] } ?: 0

        return Pair(labels[predictedIndex], probabilities[predictedIndex])
    }

    fun close() {
        interpreter.close()
    }
}
