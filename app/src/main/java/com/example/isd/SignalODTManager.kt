import android.content.Context
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

class SignalODTManager(context: Context) {
    private var interpreter: Interpreter? = null

    init {
        // 1. Załadowanie modelu z folderu assets bezpośrednio do pamięci
        val modelBuffer = loadModelFile(context, "signal_predictor_odt.tflite")

        // 2. Konfiguracja TFLite (dzięki bibliotece Select TF Ops,
        // interpreter sam zrozumie trudne operacje jak ReluGrad czy Save)
        val options = Interpreter.Options()

        interpreter = Interpreter(modelBuffer, options)
    }

    // Klasyczna funkcja odczytu pliku w systemie Android
    private fun loadModelFile(context: Context, filename: String): MappedByteBuffer {
        val fileDescriptor = context.assets.openFd(filename)
        val inputStream = FileInputStream(fileDescriptor.fileDescriptor)
        val fileChannel = inputStream.channel
        return fileChannel.map(
            FileChannel.MapMode.READ_ONLY,
            fileDescriptor.startOffset,
            fileDescriptor.declaredLength
        )
    }

    /**
     * SYGNATURA 1: Trening (Mini-batch)
     * Przyjmuje paczkę dokładnie 64 wierszy.
     */
    fun trainBatch(batchX: Array<FloatArray>, batchY: Array<FloatArray>): Float {
        require(batchX.size == 64 && batchY.size == 64) {
            "Błąd: Paczka (batch) musi mieć dokładnie 64 wiersze! Otrzymano: ${batchX.size}"
        }

        // Mapowanie wejść zgodnie z nazwami zdefiniowanymi w Pythonie
        val inputs = mapOf(
            "x" to batchX,
            "y" to batchY
        )

        // Zmienna wyjściowa, do której TFLite wpisze wartość straty (Loss)
        val lossArray = FloatArray(1)
        val outputs = mapOf("loss" to lossArray)

        // Magia dzieje się tutaj - wywołujemy sygnaturę "train"
        interpreter?.runSignature(inputs, outputs, "train")

        return lossArray[0]
    }

    /**
     * SYGNATURA 3: Zapis do pamięci podręcznej (Checkpoint)
     */
    fun saveWeights(checkpointPath: String) {
        val inputs = mapOf("checkpoint_path" to checkpointPath)

        // Ponieważ model TFLite zwraca ścieżkę zapisu jako pojedynczego Stringa (kształt []),
        // Kotlin/Java nie potrafi tego łatwo odebrać do zwykłego Stringa.
        // Najbezpieczniej jest po prostu to zignorować, przekazując null.
        // Interpreter wykona zapis na dysk i tak.
        val outputs = mapOf<String, Any>()

        interpreter?.runSignature(inputs, outputs, "save")
    }

    fun getWeights(): List<FloatArray> {
        val w1 = FloatArray(192)
        val b1 = FloatArray(64)
        val w2 = FloatArray(4096)
        val b2 = FloatArray(64)
        val w3 = FloatArray(2048)
        val b3 = FloatArray(32)
        val w4 = FloatArray(32)
        val b4 = FloatArray(1)

        val dummyInput = FloatArray(1) { 0.0f }
        val inputs = mapOf("dummy" to dummyInput)

        val outputs = mapOf(
            "w1" to w1, "b1" to b1, "w2" to w2, "b2" to b2,
            "w3" to w3, "b3" to b3, "w4" to w4, "b4" to b4
        )
        interpreter?.runSignature(inputs, outputs, "get_weights")
        return listOf(w1, b1, w2, b2, w3, b3, w4, b4)
    }

    fun setWeights(weights: List<FloatArray>) {
        val inputs = mapOf(
            "w1" to weights[0], "b1" to weights[1],
            "w2" to weights[2], "b2" to weights[3],
            "w3" to weights[4], "b3" to weights[5],
            "w4" to weights[6], "b4" to weights[7]
        )
        val outputs = mapOf<String, Any>()
        interpreter?.runSignature(inputs, outputs, "set_weights")
    }

    // Funkcja do PRAWDZIWEGO testowania modelu (bez douczania)
    fun inferBatch(batchX: Array<FloatArray>): FloatArray {
        val inputs = mapOf("x" to batchX)

        // Zależnie od Batch Size, tworzymy bufor na wyjście (64 predykcje)
        val predictionsArray = Array(batchX.size) { FloatArray(1) }
        val outputs = mapOf("predictions" to predictionsArray)

        interpreter?.runSignature(inputs, outputs, "infer")

        // Spłaszczamy do pojedynczej tablicy wyników
        return FloatArray(batchX.size) { i -> predictionsArray[i][0] }
    }

    fun close() {
        interpreter?.close()
    }
}