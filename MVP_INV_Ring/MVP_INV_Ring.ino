// MVP base inverters ring oscillator //

#include "em_cmu.h"
#include "em_gpio.h"
#include "dmadrv.h"
#include "em_prs.h"
#include "em_timer.h"
#include "em_vdac.h"
#include "sl_math_mvp.h"
#include "sl_se_manager.h"
#include "sl_se_manager_entropy.h"

#define SAMPLE_RATE   44100
#define BLOCK_SIZE    128
#define N_INVERTERS   127
#define VEC_LEN       128
#define PRS_CH_TIMER  0

uint16_t dacBufL[2][BLOCK_SIZE];
uint16_t dacBufR[2][BLOCK_SIZE];

LDMA_Descriptor_t descL[2];
LDMA_Descriptor_t descR[2];

unsigned int dmaChL = 0;
unsigned int dmaChR = 0;

volatile uint8_t readyBufIdx = 0;
volatile bool needNextBlock = false;

alignas(4) float16_t v_state[VEC_LEN];
alignas(4) float16_t v_in[VEC_LEN];
alignas(4) float16_t v_target[VEC_LEN];
alignas(4) float16_t tmp1[VEC_LEN];
alignas(4) float16_t tmp2[VEC_LEN];
alignas(8) float16_t v_link[VEC_LEN];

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

static inline uint32_t xorshift32(void) {

  uint32_t x = rngState;
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  rngState = x;
  return x;

}

static inline float frand(void) {

  return ((float)(xorshift32() & 0xFFFF) / 32768.0f) - 1.0f;

}

static inline float grand(void) {

  return (frand() + frand() + frand() + frand()) * 0.5f;

}

void setupInverterRing(void) {

  for (int i = 0; i < VEC_LEN; i++) {
    v_state[i] = (float16_t)(grand() * 0.05f);
    v_link[i]  = v_state[i];
    v_in[i]    = (float16_t)0.0f;
  }

}

static inline void ring_step_mvp(void) {

  const float16_t neg_gain   = (float16_t)-1.01f;
  const float16_t cubic_k    = (float16_t)0.25f;
  const float16_t alpha      = (float16_t)0.25f;
  const float16_t one_m_alph = (float16_t)(1.0f - alpha);

  sl_math_mvp_vector_scale_f16(v_link, one_m_alph, tmp1, VEC_LEN);
  sl_math_mvp_vector_scale_f16(v_state, alpha, tmp2, VEC_LEN);
  sl_math_mvp_vector_add_f16(tmp1, tmp2, v_link, VEC_LEN);

  v_in[0] = v_link[N_INVERTERS - 1];
  for (int i = 1; i < N_INVERTERS; i++) {
    v_in[i] = v_link[i - 1];
  }

  sl_math_mvp_vector_scale_f16(v_in, neg_gain, tmp1, VEC_LEN);
  sl_math_mvp_vector_clip_f16(tmp1, tmp1, (float16_t)-1.0f, (float16_t)1.0f, VEC_LEN);

  sl_math_mvp_vector_mult_f16(tmp1, tmp1, tmp2, VEC_LEN);
  sl_math_mvp_vector_mult_f16(tmp2, tmp1, tmp2, VEC_LEN);
  sl_math_mvp_vector_scale_f16(tmp2, cubic_k, tmp2, VEC_LEN);
  sl_math_mvp_vector_sub_f16(tmp1, tmp2, v_target, VEC_LEN);

  sl_math_mvp_vector_copy_f16(v_target, v_state, VEC_LEN);

}

void renderBlockMVP(uint8_t bufIdx) {

  static float dcStateL = 0.0f;
  static float dcStateR = 0.0f;

  for (int i = 0; i < BLOCK_SIZE; i++) {

    ring_step_mvp();

    float yL = (float)v_state[0];
    float yR = (float)v_state[N_INVERTERS / 2];

    dcStateL += 0.005f * (yL - dcStateL);
    dcStateR += 0.005f * (yR - dcStateR);

    float outL = yL - dcStateL;
    float outR = yR - dcStateR;

    if (outL >  1.0f) outL =  1.0f;
    if (outL < -1.0f) outL = -1.0f;
    if (outR >  1.0f) outR =  1.0f;
    if (outR < -1.0f) outR = -1.0f;

    dacBufL[bufIdx][i] = (uint16_t)((outL + 1.0f) * 2047.5f);
    dacBufR[bufIdx][i] = (uint16_t)((outR + 1.0f) * 2047.5f);
  }

}

bool dmaCallbackL(unsigned int channel, unsigned int sequenceNo, void *userParam) {

  readyBufIdx = (sequenceNo & 1) ? 0 : 1;
  needNextBlock = true;
  return true;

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

  sli_mvp_init();
  init_hardware_entropy();

  setupInverterRing();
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