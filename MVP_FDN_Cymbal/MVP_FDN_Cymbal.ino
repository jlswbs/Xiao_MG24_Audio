// MVP base FDN cymbal //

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
#define BLOCK_SIZE  128
#define PRS_CH_TIMER 0
#define FDN_CH 4

uint16_t dacBufL[2][BLOCK_SIZE];
uint16_t dacBufR[2][BLOCK_SIZE];

LDMA_Descriptor_t descL[2];
LDMA_Descriptor_t descR[2];

unsigned int dmaChL = 0;
unsigned int dmaChR = 0;

volatile uint8_t readyBufIdx = 0;
volatile bool needNextBlock = false;
uint32_t blockCounter = 0;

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

bool dmaCallbackL(unsigned int channel, unsigned int sequenceNo, void *userParam) {

  readyBufIdx = (sequenceNo & 1) ? 0 : 1;
  needNextBlock = true;
  return true;

}

const uint16_t fdnDelays[FDN_CH] = { 130, 88, 62, 50 };
float16_t fdnBuf0[130];
float16_t fdnBuf1[88];
float16_t fdnBuf2[62];
float16_t fdnBuf3[50];

float16_t* fdnLines[FDN_CH] = { fdnBuf0, fdnBuf1, fdnBuf2, fdnBuf3 };
uint16_t fdnIdx[FDN_CH] = { 0, 0, 0, 0 };
float16_t fdnLpState[FDN_CH] = { 0, 0, 0, 0 };

alignas(4) float16_t hadamardData[16] = {

  (float16_t) 0.707f, (float16_t) 0.707f, (float16_t) 0.0f,   (float16_t) 0.0f,
  (float16_t)-0.707f, (float16_t) 0.707f, (float16_t) 0.0f,   (float16_t) 0.0f,
  (float16_t) 0.0f,   (float16_t) 0.0f,   (float16_t) 0.707f, (float16_t) 0.707f,
  (float16_t) 0.0f,   (float16_t) 0.0f,   (float16_t)-0.707f, (float16_t) 0.707f

};

alignas(4) float16_t mixMatrixData[8] = {

  (float16_t)0.55f, (float16_t)0.0f,  (float16_t)0.55f, (float16_t)0.0f,
  (float16_t)0.0f,  (float16_t)0.55f, (float16_t)0.0f,  (float16_t)0.55f

};

alignas(4) float16_t fdnBlockIn[FDN_CH][BLOCK_SIZE];
alignas(4) float16_t fdnBlockOut[FDN_CH][BLOCK_SIZE];
alignas(4) float16_t injectBlock[BLOCK_SIZE];
alignas(4) float16_t stereoBlockOut[2][BLOCK_SIZE];

sl_math_matrix_f16_t matHadamard;
sl_math_matrix_f16_t matFdnIn;
sl_math_matrix_f16_t matFdnOut;
sl_math_matrix_f16_t matMix;
sl_math_matrix_f16_t matStereoOut;

void setupMVP_FDN() {

  sl_math_matrix_init_f16(&matHadamard, FDN_CH, FDN_CH, hadamardData);
  sl_math_matrix_init_f16(&matFdnIn, FDN_CH, BLOCK_SIZE, &fdnBlockIn[0][0]);
  sl_math_matrix_init_f16(&matFdnOut, FDN_CH, BLOCK_SIZE, &fdnBlockOut[0][0]);

  sl_math_matrix_init_f16(&matMix, 2, FDN_CH, mixMatrixData);
  sl_math_matrix_init_f16(&matStereoOut, 2, BLOCK_SIZE, &stereoBlockOut[0][0]);

}

volatile uint16_t burstRemaining = 0;
uint32_t samplesSinceBurst = 0;
const uint32_t burstIntervalSamples = 22050;
const uint16_t burstMinSamples      = 44;
const uint16_t burstMaxSamples      = 880;

static inline float noiseBurstSample(void) {

  int32_t r = fastRandom(-32768, 32767);
  return (float)r / 32768.0f;

}

const float fdnLpCoef1[FDN_CH] = { 0.90f, 0.93f, 0.96f, 0.98f };
const float fdnLpCoef2[FDN_CH] = { 0.99f, 0.96f, 0.93f, 0.90f };
const float* currentLpCoef = fdnLpCoef2;

void renderBlockMVP(uint8_t bufIdx) {

  blockCounter++;

  for (int i = 0; i < BLOCK_SIZE; i++) {
    if (burstRemaining == 0 && samplesSinceBurst >= burstIntervalSamples) {
      burstRemaining = (uint16_t)fastRandom(burstMinSamples, burstMaxSamples);
      samplesSinceBurst = 0;
      if (fastRand() & 1) {
        currentLpCoef = fdnLpCoef1;
      } else {
        currentLpCoef = fdnLpCoef2;
      }
    }
    samplesSinceBurst++;

    if (burstRemaining > 0) {
      injectBlock[i] = (float16_t)(noiseBurstSample() * 0.35f);
      burstRemaining--;
    } else {
      injectBlock[i] = (float16_t)0.0f;
    }
  }

  for (int ch = 0; ch < FDN_CH; ch++) {
    uint16_t idx = fdnIdx[ch];
    uint16_t delayLen = fdnDelays[ch];
    float16_t* line = fdnLines[ch];

    for (int i = 0; i < BLOCK_SIZE; i++) {
      fdnBlockIn[ch][i] = line[idx];
      idx++;
      if (idx >= delayLen) idx = 0;
    }

    float16_t scale = (float16_t)currentLpCoef[ch];
    sl_math_mvp_vector_scale_f16(fdnBlockIn[ch], scale, fdnBlockIn[ch], BLOCK_SIZE);
  }

  sl_math_mvp_matrix_mult_f16(&matHadamard, &matFdnIn, &matFdnOut);
  sl_math_mvp_matrix_mult_f16(&matMix, &matFdnIn, &matStereoOut);

  sl_math_mvp_vector_add_f16(fdnBlockOut[0], injectBlock, fdnBlockOut[0], BLOCK_SIZE);
  sl_math_mvp_vector_sub_f16(fdnBlockOut[1], injectBlock, fdnBlockOut[1], BLOCK_SIZE);
  sl_math_mvp_vector_add_f16(fdnBlockOut[2], injectBlock, fdnBlockOut[2], BLOCK_SIZE);
  sl_math_mvp_vector_sub_f16(fdnBlockOut[3], injectBlock, fdnBlockOut[3], BLOCK_SIZE);

  for (int ch = 0; ch < FDN_CH; ch++) {
    uint16_t idx = fdnIdx[ch];
    uint16_t delayLen = fdnDelays[ch];
    float16_t* line = fdnLines[ch];

    for (int i = 0; i < BLOCK_SIZE; i++) {
      line[idx] = fdnBlockOut[ch][i];
      idx++;
      if (idx >= delayLen) idx = 0;
    }
    fdnIdx[ch] = idx;
  }

  for (int i = 0; i < BLOCK_SIZE; i++) {
    float outL = (float)stereoBlockOut[0][i];
    float outR = (float)stereoBlockOut[1][i];

    if (outL > 1.0f) outL = 1.0f; else if (outL < -1.0f) outL = -1.0f;
    if (outR > 1.0f) outR = 1.0f; else if (outR < -1.0f) outR = -1.0f;

    dacBufL[bufIdx][i] = (uint16_t)((outL + 1.0f) * 2047.5f);
    dacBufR[bufIdx][i] = (uint16_t)((outR + 1.0f) * 2047.5f);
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
  setupMVP_FDN();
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