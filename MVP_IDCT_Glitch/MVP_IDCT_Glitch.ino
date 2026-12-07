// MVP base IDCT glitch ambient with FDN reverb //

#include "em_cmu.h"
#include "em_gpio.h"
#include "dmadrv.h"
#include "em_prs.h"
#include "em_timer.h"
#include "em_vdac.h"
#include "sl_math_mvp.h"
#include "sl_se_manager.h"
#include "sl_se_manager_entropy.h"

#define SAMPLE_RATE 44100
#define BLOCK_SIZE  256
#define PRS_CH_TIMER 0

alignas(4) float16_t idctMatrixData[BLOCK_SIZE * BLOCK_SIZE];
alignas(4) float16_t spectrumData[BLOCK_SIZE];
alignas(4) float16_t audioOutData[BLOCK_SIZE];

sl_math_matrix_f16_t matIDCT;
sl_math_matrix_f16_t matSpectrum;
sl_math_matrix_f16_t matAudioOut;

uint16_t dacBufL[2][BLOCK_SIZE];
uint16_t dacBufR[2][BLOCK_SIZE];

LDMA_Descriptor_t descL[2];
LDMA_Descriptor_t descR[2];

unsigned int dmaChL = 0;
unsigned int dmaChR = 0;

volatile uint8_t readyBufIdx = 0;
volatile bool needNextBlock = false;
uint32_t blockCounter = 0;

float bandEnergy[BLOCK_SIZE];

bool dmaCallbackL(unsigned int channel, unsigned int sequenceNo, void *userParam) {

  readyBufIdx = (sequenceNo & 1) ? 0 : 1;
  needNextBlock = true;
  return true;
  
}

static uint32_t rngState = 0x12345678u;

static void init_hardware_entropy(void) {

  sl_se_command_context_t cmd_ctx;
  uint32_t trng_seed = 0;

  sl_se_init();
  sl_se_init_command_context(&cmd_ctx);

  if (sl_se_get_random(&cmd_ctx, &trng_seed, sizeof(trng_seed)) == SL_STATUS_OK && trng_seed != 0) {
    rngState = trng_seed;
  } else {
    rngState ^= DWT->CYCCNT;
  }

}

static inline uint32_t fastRand() {

  uint32_t x = rngState;
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  return rngState = x;

}

static inline int32_t fastRandom(int32_t minVal, int32_t maxVal) {

  return minVal + (fastRand() % (maxVal - minVal));

}

void setupMVP_IDCT() {

  sli_mvp_init();

  float norm0 = sqrtf(1.0f / (float)BLOCK_SIZE);
  float normK = sqrtf(2.0f / (float)BLOCK_SIZE);

  for (int n = 0; n < BLOCK_SIZE; n++) {
    for (int k = 0; k < BLOCK_SIZE; k++) {
      float scale = (k == 0) ? norm0 : normK;
      float val = scale * cosf((M_PI / (float)BLOCK_SIZE) * ((float)n + 0.5f) * (float)k);
      idctMatrixData[n * BLOCK_SIZE + k] = (float16_t)val;
    }
  }

  sl_math_matrix_init_f16(&matIDCT, BLOCK_SIZE, BLOCK_SIZE, idctMatrixData);
  sl_math_matrix_init_f16(&matSpectrum, BLOCK_SIZE, 1, spectrumData);
  sl_math_matrix_init_f16(&matAudioOut, BLOCK_SIZE, 1, audioOutData);

  for (int k = 0; k < BLOCK_SIZE; k++) {
    spectrumData[k] = (float16_t)0.0f;
  }

}

#define NUM_MASKS 4
alignas(4) float16_t spectralMasks[NUM_MASKS][BLOCK_SIZE];
alignas(4) float16_t decayVector[BLOCK_SIZE];
alignas(4) float16_t tempSpectrum[BLOCK_SIZE];

void setupMVP_GlitchMasks() {

  for (int k = 0; k < BLOCK_SIZE; k++) {
    decayVector[k] = (float16_t)(0.985f - (k * 0.00025f));
    spectralMasks[0][k] = (float16_t)((k % 3 == 0) ? 0.0f : 0.85f);
    spectralMasks[1][k] = (float16_t)((k % 2 == 0) ? -0.85f : 0.85f);
    spectralMasks[2][k] = (float16_t)((k % 7 == 0) ? 1.15f : 0.35f);
    spectralMasks[3][k] = (float16_t)((k < 12 || k > 90) ? 1.0f : 0.0f);
  }

  decayVector[0] = (float16_t)0.0f;

}

#define FDN_LINES 4
#define FDN_BUF_LEN 4096

alignas(4) float16_t fdnDelayBuf[FDN_LINES][FDN_BUF_LEN];
alignas(4) float16_t fdnLineOut[FDN_LINES];
alignas(4) float16_t fdnFeedback[FDN_LINES];
alignas(4) float16_t fdnMatrixData[FDN_LINES * FDN_LINES];
sl_math_matrix_f16_t matFDN;

uint16_t fdnWriteIdx[FDN_LINES];
uint16_t fdnDelayLen[FDN_LINES] = {1123, 1471, 1877, 2131};

void setupFDNMatrix() {

  float n = (float)FDN_LINES;
  for (int i = 0; i < FDN_LINES; i++) {
    for (int j = 0; j < FDN_LINES; j++) {
      fdnMatrixData[i * FDN_LINES + j] = (i == j) ? (1.0f - 2.0f/n) : (-2.0f/n);
    }
  }
  sl_math_matrix_init_f16(&matFDN, FDN_LINES, FDN_LINES, fdnMatrixData);

}

void processFDN(float16_t *input, float16_t *output, int blockSize) {

  for (int n = 0; n < blockSize; n++) {

    for (int l = 0; l < FDN_LINES; l++) {
      uint16_t readIdx = (fdnWriteIdx[l] + FDN_BUF_LEN - fdnDelayLen[l]) % FDN_BUF_LEN;
      fdnLineOut[l] = fdnDelayBuf[l][readIdx];
    }

    float16_t mixed[FDN_LINES];

    for (int i = 0; i < FDN_LINES; i++) {
      float sum = 0;
      for (int j = 0; j < FDN_LINES; j++) {
        sum += fdnMatrixData[i * FDN_LINES + j] * fdnLineOut[j];
      }
      mixed[i] = sum;
    }

    for (int l = 0; l < FDN_LINES; l++) {
      float damped = mixed[l] * 0.98f;
      fdnDelayBuf[l][fdnWriteIdx[l]] = (float16_t)(damped + input[n] * 0.3f);
      fdnWriteIdx[l] = (fdnWriteIdx[l] + 1) % FDN_BUF_LEN;
    }

    float wet = 0;
    for (int l = 0; l < FDN_LINES; l++) wet += fdnLineOut[l];
    output[n] = input[n] * 0.7f + wet * 0.3f;
  }

}

void applySoftClipMVP() {

  const float16_t amount = (float16_t)0.25f;

  sl_math_mvp_vector_mult_f16(spectrumData, spectrumData, tempSpectrum, BLOCK_SIZE);
  sl_math_mvp_vector_mult_f16(tempSpectrum, spectrumData, audioOutData, BLOCK_SIZE);
  sl_math_mvp_vector_scale_f16(audioOutData, amount, tempSpectrum, BLOCK_SIZE);
  sl_math_mvp_vector_sub_f16(spectrumData, tempSpectrum, audioOutData, BLOCK_SIZE);
  sl_math_mvp_vector_copy_f16(audioOutData, spectrumData, BLOCK_SIZE);

}

void renderBlockMVP(uint8_t bufIdx) {

  blockCounter++;

  static uint8_t activeMask = 0;
  static uint8_t shiftMode = 0;
  static uint16_t burstTimer = 0;

  if (burstTimer == 0) {
    burstTimer = fastRandom(6, 35);
    activeMask = fastRandom(0, NUM_MASKS);
    shiftMode = fastRandom(0, 4);

    if (fastRandom(0, 100) < 25) {
      sl_math_mvp_vector_scale_f16(spectrumData, (float16_t)0.0f, spectrumData, BLOCK_SIZE);
    } else {
      int startBin = fastRandom(2, BLOCK_SIZE - 20);
      int width = fastRandom(4, 18);
      for (int k = startBin; k < startBin + width; k++) {
        spectrumData[k] = (float16_t)((fastRandom(0, 2) ? 1.3f : -1.3f));
      }
    }
  }
  burstTimer--;

  if (shiftMode == 1) {
    memmove(&spectrumData[2], &spectrumData[1], (BLOCK_SIZE - 2) * sizeof(float16_t));
    spectrumData[1] = (float16_t)0.0f;
  } else if (shiftMode == 2) {
    memmove(&spectrumData[1], &spectrumData[2], (BLOCK_SIZE - 2) * sizeof(float16_t));
    spectrumData[BLOCK_SIZE - 1] = (float16_t)0.0f;
  }

  sl_math_mvp_vector_mult_f16(spectrumData, decayVector, spectrumData, BLOCK_SIZE);
  sl_math_mvp_vector_mult_f16(spectrumData, spectralMasks[activeMask], spectrumData, BLOCK_SIZE);

  if (shiftMode == 3) {
    sl_math_mvp_vector_add_f16(spectrumData, &spectrumData[4], spectrumData, BLOCK_SIZE - 4);
  }

  sl_math_mvp_vector_clip_f16(spectrumData, spectrumData, (float16_t)-1.0f, (float16_t)1.0f, BLOCK_SIZE);

  applySoftClipMVP();

  spectrumData[0] = (float16_t)0.0f;

  sl_math_mvp_matrix_mult_f16(&matIDCT, &matSpectrum, &matAudioOut);

  float16_t wetOut[BLOCK_SIZE];
  processFDN(audioOutData, wetOut, BLOCK_SIZE);

  sl_math_mvp_vector_clip_f16(wetOut, wetOut, (float16_t)-1.0f, (float16_t)1.0f, BLOCK_SIZE);

  for (int i = 0; i < BLOCK_SIZE; i++) {
    uint16_t dacL = (uint16_t)(((float)wetOut[i] + 1.0f) * 2047.5f);
    uint16_t dacR = (uint16_t)(((float)wetOut[BLOCK_SIZE - 1 - i] + 1.0f) * 2047.5f);
    dacBufL[bufIdx][i] = dacL;
    dacBufR[bufIdx][i] = dacR;
  }

}

void setupVDAC_PRS_Mode() {

  CMU_ClockEnable(cmuClock_VDAC0, true);
  CMU_ClockEnable(cmuClock_GPIO, true);
  CMU_ClockEnable(cmuClock_PRS, true);

  GPIO_PinModeSet(gpioPortC, 0, gpioModeDisabled, 0);
  GPIO_PinModeSet(gpioPortC, 2, gpioModeDisabled, 0);
  GPIO->CDBUSALLOC |= GPIO_CDBUSALLOC_CDEVEN0_VDAC0CH0;
  GPIO->CDBUSALLOC |= GPIO_CDBUSALLOC_CDEVEN1_VDAC0CH1;

  PRS_SourceAsyncSignalSet(PRS_CH_TIMER, PRS_ASYNC_CH_CTRL_SOURCESEL_TIMER2, PRS_TIMER2_OF);
  PRS_ConnectConsumer(PRS_CH_TIMER, prsTypeAsync, prsConsumerVDAC0_ASYNCTRIGCH0);
  PRS_ConnectConsumer(PRS_CH_TIMER, prsTypeAsync, prsConsumerVDAC0_ASYNCTRIGCH1);

  VDAC_Init_TypeDef vdacInit = VDAC_INIT_DEFAULT;
  vdacInit.prescaler = VDAC_PrescaleCalc(VDAC0, 1000000);
  vdacInit.reference = vdacRef2V5;
  VDAC_Init(VDAC0, &vdacInit);

  VDAC_InitChannel_TypeDef vdacCh0Init = VDAC_INITCHANNEL_DEFAULT;
  vdacCh0Init.enable = true;
  vdacCh0Init.mainOutEnable = false;
  vdacCh0Init.auxOutEnable = true;
  vdacCh0Init.port = vdacChPortC;
  vdacCh0Init.pin = 0;
  vdacCh0Init.trigMode = vdacTrigModeAsyncPrs;
  VDAC_InitChannel(VDAC0, &vdacCh0Init, 0);

  VDAC_InitChannel_TypeDef vdacCh1Init = VDAC_INITCHANNEL_DEFAULT;
  vdacCh1Init.enable = true;
  vdacCh1Init.mainOutEnable = false;
  vdacCh1Init.auxOutEnable = true;
  vdacCh1Init.port = vdacChPortC;
  vdacCh1Init.pin = 2;
  vdacCh1Init.trigMode = vdacTrigModeAsyncPrs;
  VDAC_InitChannel(VDAC0, &vdacCh1Init, 1);

  VDAC_Enable(VDAC0, 0, true);
  VDAC_Enable(VDAC0, 1, true);

}

void setupDMA_PingPong() {

  DMADRV_Init();
  DMADRV_AllocateChannel(&dmaChL, NULL);
  DMADRV_AllocateChannel(&dmaChR, NULL);

  LDMA_TransferCfg_t periTransferL = LDMA_TRANSFER_CFG_PERIPHERAL(ldmaPeripheralSignal_VDAC0CH0REQ);
  LDMA_TransferCfg_t periTransferR = LDMA_TRANSFER_CFG_PERIPHERAL(ldmaPeripheralSignal_VDAC0CH1REQ);

  descL[0] = (LDMA_Descriptor_t)LDMA_DESCRIPTOR_LINKREL_M2P_BYTE(
      &dacBufL[0][0], &VDAC0->CH0F, BLOCK_SIZE, 1);
  descL[0].xfer.size = ldmaCtrlSizeHalf;
  descL[0].xfer.doneIfs = 1;

  descL[1] = (LDMA_Descriptor_t)LDMA_DESCRIPTOR_LINKREL_M2P_BYTE(
      &dacBufL[1][0], &VDAC0->CH0F, BLOCK_SIZE, -1);
  descL[1].xfer.size = ldmaCtrlSizeHalf;
  descL[1].xfer.doneIfs = 1;

  descR[0] = (LDMA_Descriptor_t)LDMA_DESCRIPTOR_LINKREL_M2P_BYTE(
      &dacBufR[0][0], &VDAC0->CH1F, BLOCK_SIZE, 1);
  descR[0].xfer.size = ldmaCtrlSizeHalf;
  descR[0].xfer.doneIfs = 0;

  descR[1] = (LDMA_Descriptor_t)LDMA_DESCRIPTOR_LINKREL_M2P_BYTE(
      &dacBufR[1][0], &VDAC0->CH1F, BLOCK_SIZE, -1);
  descR[1].xfer.size = ldmaCtrlSizeHalf;
  descR[1].xfer.doneIfs = 0;

  DMADRV_LdmaStartTransfer(dmaChL, &periTransferL, &descL[0], dmaCallbackL, NULL);
  DMADRV_LdmaStartTransfer(dmaChR, &periTransferR, &descR[0], NULL, NULL);

}

void setupTimer_PRS() {

  CMU_ClockEnable(cmuClock_TIMER2, true);
  TIMER_Init_TypeDef timerInit = TIMER_INIT_DEFAULT;
  timerInit.enable = false;
  TIMER_Init(TIMER2, &timerInit);

  uint32_t topValue = (CMU_ClockFreqGet(cmuClock_TIMER2) / SAMPLE_RATE) - 1;
  TIMER_TopSet(TIMER2, topValue);
  TIMER_Enable(TIMER2, true);

}

void setup() {

  init_hardware_entropy();
  setupFDNMatrix();
  setupMVP_GlitchMasks();

  setupMVP_IDCT();
  renderBlockMVP(0);
  renderBlockMVP(1);
  setupVDAC_PRS_Mode();
  setupDMA_PingPong();
  setupTimer_PRS();

}

void loop() {

  if (needNextBlock) {
    needNextBlock = false;
    renderBlockMVP(readyBufIdx);
  }

}