package dev.starling.mobile

import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Test

class StarlingRecognitionServiceTest {
    @Test
    fun resultKeyMatchesAndroidSpeechRecognizerContract() {
        // RecognitionListener.onPartialResults / onResults read
        // SpeechRecognizer.RESULTS_RECOGNITION ("results_recognition"), NOT
        // RecognizerIntent.EXTRA_RESULTS ("android.speech.extra.RESULTS").
        assertEquals(SpeechRecognizer.RESULTS_RECOGNITION, StarlingRecognitionService.RESULT_KEY)
        assertNotEquals(RecognizerIntent.EXTRA_RESULTS, StarlingRecognitionService.RESULT_KEY)
    }
}
