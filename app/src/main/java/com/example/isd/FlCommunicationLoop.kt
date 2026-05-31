package com.example.isd

import SignalODTManager
import dev.flwr.android.grpc.*
import com.google.protobuf.ByteString
import io.grpc.ManagedChannel
import io.grpc.stub.StreamObserver
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.CountDownLatch

class FlCommunicationLoop(
    private val channel: ManagedChannel,
    private val odtManager: SignalODTManager,
    private val localDataX: List<FloatArray>,
    private val localDataY: List<FloatArray>,
    private val isAttacker: Boolean
) {
    private var lastRealLoss = 100.0f

    // --- TRANSLATORY DANYCH (Z obsługą formatu NumPy .npy) ---
    private fun decodeWeights(parameters: Parameters): List<FloatArray> {
        return parameters.tensorsList.map { byteString ->
            val buffer = byteString.asReadOnlyByteBuffer().order(ByteOrder.LITTLE_ENDIAN)

            // Format .npy zaczyna się od 8 bajtów (magiczny ciąg i wersja)
            buffer.position(8)
            val headerLen = buffer.short.toInt() // Odczytujemy długość nagłówka
            buffer.position(10 + headerLen) // Przeskakujemy cały nagłówek tekstowy

            // Odczytujemy czyste dane matematyczne
            val floatArray = FloatArray((buffer.limit() - buffer.position()) / 4)
            buffer.asFloatBuffer().get(floatArray)
            floatArray
        }
    }

    private fun encodeWeights(weights: List<FloatArray>): Parameters {
        val tensors = weights.map { floatArray ->
            // Budujemy słownik nagłówka w formacie wymaganym przez Python NumPy
            val dict = "{'descr': '<f4', 'fortran_order': False, 'shape': (${floatArray.size},), }"

            // Format .npy wymaga, aby całkowity rozmiar nagłówka był podzielny przez 64 bajty
            var headerLen = dict.length + 1
            val padding = 64 - ((10 + headerLen) % 64)
            val paddedDict = dict.padEnd(dict.length + padding, ' ') + "\n"
            headerLen = paddedDict.length

            // Alokujemy bufor: 10 bajtów metadanych + nagłówek + dane
            val buffer = ByteBuffer.allocate(10 + headerLen + floatArray.size * 4).order(ByteOrder.LITTLE_ENDIAN)

            // Zapisujemy Magiczny Ciąg NumPy i Wersję (1.0)
            buffer.put(0x93.toByte()).put("NUMPY".toByteArray(Charsets.US_ASCII))
            buffer.put(1.toByte()).put(0.toByte())
            buffer.putShort(headerLen.toShort())

            // Zapisujemy wyrównany słownik
            buffer.put(paddedDict.toByteArray(Charsets.US_ASCII))

            // Zapisujemy surowe wagi TFLite
            buffer.asFloatBuffer().put(floatArray)

            buffer.position(buffer.capacity())
            buffer.rewind()
            ByteString.copyFrom(buffer)
        }
        return Parameters.newBuilder().setTensorType("NDArray").addAllTensors(tensors).build()
    }
    // ----------------------------------------------------------

    fun start(onLog: (String) -> Unit) {
        val finishLatch = CountDownLatch(1)
        val asyncStub = FlowerServiceGrpc.newStub(channel)
        lateinit var requestObserver: StreamObserver<ClientMessage>
        val statusOk = ClientStatus.newBuilder().setCode(0).setMessage("OK").build()

        requestObserver = asyncStub.join(object : StreamObserver<ServerMessage> {
            override fun onNext(msg: ServerMessage) {
                try {
                    when (msg.msgCase) {
                        ServerMessage.MsgCase.GET_PARAMETERS_INS -> {
                            val localWeights = odtManager.getWeights()
                            val reply = ClientMessage.newBuilder()
                                .setGetParametersRes(GetParametersRes.newBuilder()
                                    .setStatus(statusOk)
                                    .setParameters(encodeWeights(localWeights))
                                    .build())
                                .build()
                            requestObserver.onNext(reply)
                        }

                        ServerMessage.MsgCase.FIT_INS -> {
                            CoroutineScope(Dispatchers.Default).launch {
                                // Pobranie numeru rundy z konfiguracji serwera
                                val config = msg.fitIns.configMap
                                val serverRound = config["server_round"]?.let {
                                    if (it.hasSint64()) it.sint64 else it.double.toLong()
                                } ?: 1L

                                onLog("Rozpoczynam FIT dla rundy $serverRound / 50")

                                // LOGIKA PFL (Federated Personalization)
                                if (serverRound <= 40) {
                                    onLog("Faza Globalna: Pobieram i aplikuję wagi z serwera...")
                                    val globalWeights = decodeWeights(msg.fitIns.parameters)
                                    odtManager.setWeights(globalWeights)
                                } else {
                                    onLog("Faza PFL: Ignoruję globalne wagi. Trenuję model spersonalizowany.")
                                }

                                // Lokalny trening
                                var totalLoss = 0.0f
                                val batchSize = 64
                                val maxBatchesPerRound = 200

                                val batchX = Array(batchSize) { FloatArray(3) }
                                val batchY = Array(batchSize) { FloatArray(1) }

                                for (b in 0 until maxBatchesPerRound) {
                                    // Prawdziwe losowanie: każdy wiersz w paczce jest wyciągnięty z losowego miejsca w pliku
                                    for (i in 0 until batchSize) {
                                        val randomIndex = (Math.random() * localDataX.size).toInt()
                                        batchX[i] = localDataX[randomIndex]

                                        // LOGIKA ATAKU (Data Poisoning)
                                        if (isAttacker) {
                                            batchY[i] = floatArrayOf(1.0f - localDataY[randomIndex][0])
                                        } else {
                                            batchY[i] = localDataY[randomIndex]
                                        }
                                    }

                                    totalLoss += odtManager.trainBatch(batchX, batchY)
                                }

                                lastRealLoss = totalLoss / maxBatchesPerRound
                                onLog("Runda $serverRound: Trening zakończony. MSE: $lastRealLoss")

                                val updatedWeights = odtManager.getWeights()

                                val reply = ClientMessage.newBuilder()
                                    .setFitRes(FitRes.newBuilder()
                                        .setStatus(statusOk)
                                        .setParameters(encodeWeights(updatedWeights))
                                        .setNumExamples((maxBatchesPerRound * batchSize).toLong())
                                        .build())
                                    .build()
                                requestObserver.onNext(reply)
                            }
                        }

                        ServerMessage.MsgCase.EVALUATE_INS -> {
                            CoroutineScope(Dispatchers.Default).launch {
                                // Pobranie numeru rundy ewaluacyjnej
                                val config = msg.evaluateIns.configMap
                                val serverRound = config["server_round"]?.let {
                                    if (it.hasSint64()) it.sint64 else it.double.toLong()
                                } ?: 1L

                                onLog("Rozpoczynam EVALUATE dla rundy $serverRound / 50")

                                // LOGIKA PFL (Federated Personalization)
                                if (serverRound <= 40) {
                                    val globalWeights = decodeWeights(msg.evaluateIns.parameters)
                                    odtManager.setWeights(globalWeights)
                                } else {
                                    onLog("Faza PFL: Oceniam jakość modelu zoptymalizowanego lokalnie.")
                                }

                                val evalBatchSize = 64
                                val numEvalExamples = evalBatchSize * 200
                                val numBatches = numEvalExamples / evalBatchSize

                                var totalAbsoluteError = 0.0f
                                var correctPredictions = 0
                                var processedExamples = 0

                                val accuracyThreshold = 0.25f // Próg 10% (0.1 w znormalizowanej skali [0, 1])

                                for (b in 0 until numBatches) {
                                    val batchX = Array(evalBatchSize) { FloatArray(3) }
                                    val batchY = Array(evalBatchSize) { FloatArray(1) }

                                    for (i in 0 until evalBatchSize) {
                                        val randomIndex = (Math.random() * localDataX.size).toInt()
                                        batchX[i] = localDataX[randomIndex]
                                        batchY[i] = localDataY[randomIndex]
                                    }

                                    val predictions = odtManager.inferBatch(batchX)

                                    for (i in predictions.indices) {
                                        val actual = batchY[i][0]
                                        val predicted = predictions[i]
                                        val error = Math.abs(actual - predicted)

                                        totalAbsoluteError += error
                                        if (error <= accuracyThreshold) {
                                            correctPredictions++
                                        }
                                        processedExamples++
                                    }
                                }

                                val realMeanAbsoluteError = totalAbsoluteError / processedExamples
                                val realAccuracy = correctPredictions.toFloat() / processedExamples

                                onLog("Ewaluacja R$serverRound - Prawdziwy MAE: $realMeanAbsoluteError | Skuteczność: ${realAccuracy * 100}%")

                                val reply = ClientMessage.newBuilder()
                                    .setEvaluateRes(EvaluateRes.newBuilder()
                                        .setStatus(statusOk)
                                        .setLoss(realMeanAbsoluteError)
                                        .setNumExamples(processedExamples.toLong())
                                        .putMetrics("accuracy", Scalar.newBuilder().setDouble(realAccuracy.toDouble()).build())
                                        .build())
                                    .build()
                                requestObserver.onNext(reply)
                            }
                        }

                        ServerMessage.MsgCase.RECONNECT_INS -> {
                            val reply = ClientMessage.newBuilder().setDisconnectRes(DisconnectRes.newBuilder().setReason("Koniec").build()).build()
                            requestObserver.onNext(reply)
                            requestObserver.onCompleted()
                            finishLatch.countDown()
                        }
                        else -> {}
                    }
                } catch (e: Exception) { onLog("Błąd: ${e.message}") }
            }
            override fun onError(t: Throwable) { finishLatch.countDown() }
            override fun onCompleted() { finishLatch.countDown() }
        })
        finishLatch.await()
    }
}