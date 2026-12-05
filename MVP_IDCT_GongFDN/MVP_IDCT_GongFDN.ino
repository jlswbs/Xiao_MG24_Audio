// MVP base IDCT gong with FDN reverb //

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

#define FDN_CH 4
const uint16_t fdnDelays[FDN_CH] = { 1481, 1879, 2281, 2749 };

float16_t fdnBuf0[1481];
float16_t fdnBuf1[1879];
float16_t fdnBuf2[2281];
float16_t fdnBuf3[2749];
float16_t* fdnLines[FDN_CH] = { fdnBuf0, fdnBuf1, fdnBuf2, fdnBuf3 };
uint16_t fdnIdx[FDN_CH] = { 0, 0, 0, 0 };
float16_t fdnLpState[FDN_CH] = { 0, 0, 0, 0 };

alignas(4) float16_t hadamardData[16] = {

  (float16_t) 0.47f, (float16_t) 0.47f, (float16_t) 0.47f, (float16_t) 0.47f,
  (float16_t) 0.47f, (float16_t)-0.47f, (float16_t) 0.47f, (float16_t)-0.47f,
  (float16_t) 0.47f, (float16_t) 0.47f, (float16_t)-0.47f, (float16_t)-0.47f,
  (float16_t) 0.47f, (float16_t)-0.47f, (float16_t)-0.47f, (float16_t) 0.47f

};

alignas(4) float16_t fdnReadVec[FDN_CH];
alignas(4) float16_t fdnWriteVec[FDN_CH];

sl_math_matrix_f16_t matHadamard;
sl_math_matrix_f16_t matFdnIn;
sl_math_matrix_f16_t matFdnOut;

void setupMVP_FDN() {

  sl_math_matrix_init_f16(&matHadamard, FDN_CH, FDN_CH, hadamardData);
  sl_math_matrix_init_f16(&matFdnIn, FDN_CH, 1, fdnReadVec);
  sl_math_matrix_init_f16(&matFdnOut, FDN_CH, 1, fdnWriteVec);

}

void renderBlockMVP(uint8_t bufIdx) {

  blockCounter++;

  if (blockCounter % 200 == 1) {
    for (int k = 1; k < BLOCK_SIZE; k++) {
      if (fastRandom(0, 100) < 10) {
        bandEnergy[k] = (float)fastRandom(-1500, 1500) / 1000.0f;
      }
    }
  }

  for (int k = 1; k < BLOCK_SIZE; k++) {
    float decay = 0.993f - (k * 0.00012f);
    bandEnergy[k] *= decay;
    spectrumData[k] = (float16_t)(bandEnergy[k]);
  }
  spectrumData[0] = (float16_t)0.0f;

  sl_math_mvp_matrix_mult_f16(&matIDCT, &matSpectrum, &matAudioOut);
  sl_math_mvp_vector_clip_f16(audioOutData, audioOutData, (float16_t)-1.0f, (float16_t)1.0f, BLOCK_SIZE);

  for (int i = 0; i < BLOCK_SIZE; i++) {
    float dry = (float)audioOutData[i];

    for (int ch = 0; ch < FDN_CH; ch++) {
      float delayed = (float)fdnLines[ch][fdnIdx[ch]];
      fdnLpState[ch] = (float16_t)(delayed * 0.75f + (float)fdnLpState[ch] * 0.25f);
      fdnReadVec[ch] = fdnLpState[ch];
    }

    sl_math_mvp_matrix_mult_f16(&matHadamard, &matFdnIn, &matFdnOut);

    float16_t inputInject = (float16_t)(dry * 0.35f);
    for (int ch = 0; ch < FDN_CH; ch++) {
      float16_t val = (ch & 1) ? (fdnWriteVec[ch] - inputInject) : (fdnWriteVec[ch] + inputInject);
      fdnLines[ch][fdnIdx[ch]] = val;
      fdnIdx[ch]++;
      if (fdnIdx[ch] >= fdnDelays[ch]) fdnIdx[ch] = 0;
    }

    float wetL = ((float)fdnReadVec[0] + (float)fdnReadVec[2]) * 0.55f;
    float wetR = ((float)fdnReadVec[1] + (float)fdnReadVec[3]) * 0.55f;

    float outL = dry * 0.65f + wetL;
    float outR = dry * 0.65f + wetR;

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